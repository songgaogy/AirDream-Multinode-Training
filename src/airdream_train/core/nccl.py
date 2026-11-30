# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Verify actual NCCL data channels from ``NCCL_DEBUG=INFO`` logs, independently of the bootstrap.

Cross-node data must travel over InfiniBand with GPUDirect RDMA
(``NET/IB/<rail>/GDRDMA``). A cross-node channel over ``NET/Socket``, plain
``NET/IB`` without GDR, or any non-network transport fails verification. Every
node must show matching cross-node sends and receives, and peers must emit the
matching endpoint of each observed connection.

Works for one log per rank (PyTorch) and one log per controller (JAX): each
channel line carries its reporting CUDA device as ``[ordinal] NCCL INFO``.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

__all__ = ["CHANNEL", "COMM", "HCA", "IB_GDR", "parse_node_logs", "pci_number", "verify_reports"]

CHANNEL = re.compile(
    r"NCCL INFO Channel\s+(\d+)(?:/(\d+))?\s*:\s*"
    r"(\d+)\[(\d+)\]\s*->\s*(\d+)\[(\d+)\]"
    r"(?:\s+\[(send|receive)\])?\s+via\s+(\S+)"
)
COMM = re.compile(
    r"NCCL INFO ncclComm\w+.*?\bcomm (\S+) rank (\d+) nranks (\d+) "
    r"cudaDev (\d+) nvmlDev (\d+) busId (\S+) "
    r"(?:commId (\S+)|parent (\S+) splitCount (\d+) color (-?\d+) key -?\d+)"
    r" - Init COMPLETE"
)
HCA = re.compile(r"\[(\d+)\]([\w]+:\d+)/IB")
IB_GDR = re.compile(r"^NET/IB/(\d+)(?:\(\d+\))?/GDRDMA(?:\b|$)")
REPORTER = re.compile(r"\[(\d+)\] NCCL INFO Channel\s")
MAX_LOG_BYTES = 16 * 1024 * 1024


def pci_number(bdf: str) -> int:
    """Encode a PCI address (``dddd:bb:dd.f``) as NCCL prints ``busId`` (hexadecimal)."""
    domain, bus, device, function = (int(part, 16) for part in re.split(r"[:.]", bdf))
    return domain << 20 | bus << 12 | device << 4 | function


def parse_node_logs(
    paths: Sequence[str | Path], *, slot: int, devices: Mapping[int, str], max_bytes: int = MAX_LOG_BYTES,
) -> dict:
    """Project one node's NCCL logs onto the evidence that :func:`verify_reports` compares.

    ``devices`` maps each local CUDA ordinal to its PCI address; every
    communicator line must match it. Logs are bounded by ``max_bytes`` each.
    """
    if not paths:
        raise ValueError(f"no NCCL logs for slot {slot}")
    known = {int(ordinal): bdf for ordinal, bdf in devices.items()}
    ids: dict[str, str] = {}
    advertised: dict[str, str] = {}
    communicators: set[tuple] = set()
    edges: set[tuple] = set()
    snapshots = []
    for path in paths:
        with Path(path).open("rb") as stream:
            raw = stream.read(max_bytes + 1)
        if len(raw) > max_bytes:
            raise ValueError(f"NCCL log in slot {slot} exceeded {max_bytes} bytes: {path}")
        snapshots.append({"log": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
        for line in raw.decode(errors="replace").splitlines():
            if "NET/IB : Using " in line:
                for index, port in HCA.findall(line):
                    if advertised.setdefault(index, port) != port:
                        raise ValueError(f"NCCL HCA index {index} changed in slot {slot}")
            elif match := COMM.search(line):
                pointer, rank, size, ordinal, nvml, bus, uid, parent, split, color = match.groups()
                rank_i, size_i, ordinal_i, nvml_i = map(int, (rank, size, ordinal, nvml))
                if ordinal_i not in known or pci_number(known[ordinal_i]) != int(bus, 16):
                    raise ValueError(f"NCCL device ordinal/PCI mismatch in slot {slot}: {line}")
                if parent:
                    if parent not in ids:
                        raise ValueError(f"missing NCCL parent communicator in slot {slot}: {line}")
                    uid = f"{ids[parent]}/split-{split}-color-{color}"
                ids[pointer] = uid
                communicators.add((uid, size_i, rank_i, ordinal_i, nvml_i))
            elif match := CHANNEL.search(line):
                channel, connection, start, start_gpu, end, end_gpu, direction, transport = match.groups()
                reporter = REPORTER.search(line)
                if not reporter or int(reporter[1]) not in known:
                    raise ValueError(f"NCCL channel has an unknown reporting device in slot {slot}: {line}")
                edges.add((int(reporter[1]), int(channel), int(connection or 0), int(start), int(start_gpu),
                           int(end), int(end_gpu), direction, transport))
            elif " NCCL INFO Channel " in line and "->" in line and " via " in line:
                raise ValueError(f"unrecognized NCCL channel in slot {slot}: {line}")
    return {
        "slot": slot, "logs": snapshots, "devices": {str(i): bdf for i, bdf in sorted(known.items())},
        "communicators": sorted(communicators, key=str), "channels": sorted(edges, key=str), "hcas": advertised,
    }


def verify_reports(
    reports: Sequence[Mapping], *, require_world: bool = False, require_replicas: bool = False,
) -> dict:
    """Verify matched cross-node IB/GDR sends and receives and, optionally, required groups.

    ``reports`` come from :func:`parse_node_logs`, one per node slot in order.
    ``require_world`` demands a bidirectional world communicator;
    ``require_replicas`` one bidirectional communicator per local lane across
    nodes (the HSDP replica groups). A single node has no cross-node traffic and
    passes after its communicators are checked for completeness.
    """
    slots = range(len(reports))
    if not reports or [report["slot"] for report in reports] != list(slots):
        raise ValueError("expected one NCCL report for every contiguous node slot")
    widths = {len(report["devices"]) for report in reports}
    if len(widths) != 1 or not next(iter(widths)):
        raise ValueError("NCCL node device grants differ or are empty")
    width = widths.pop()

    members: dict[tuple[str, int], dict[int, dict]] = defaultdict(dict)
    identities: dict[tuple[int, int], set[tuple[str, int]]] = defaultdict(set)
    for report in reports:
        slot = report["slot"]
        for uid, size, rank, ordinal, nvml in report["communicators"]:
            device = {"pci_bdf": report["devices"][str(ordinal)], "slot": slot,
                      "cuda_ordinal": ordinal, "nvml_ordinal": nvml}
            if members[uid, size].setdefault(rank, device) != device:
                raise ValueError(f"conflicting assignment in NCCL communicator {uid}")
            identities[slot, ordinal].add((uid, size))
    if not members or any(set(group) != set(range(size)) for (_, size), group in members.items()):
        raise ValueError("NCCL communicator logs are incomplete")
    groups = [{"id": uid, "size": size, "node_count": len({device["slot"] for device in group.values()})}
              for (uid, size), group in sorted(members.items())]
    if len(reports) == 1:
        return {"passed": True, "nodes": 1, "world_size": width, "data_transport": "intra-node",
                "communicators": groups}

    directions = {(slot, direction) for slot in slots for direction in ("send", "receive")}
    endpoints: Counter[tuple[int, str]] = Counter()
    hcas: dict[int, set[str]] = defaultdict(set)
    peer_endpoints: dict[tuple, set[tuple[int, str]]] = defaultdict(set)
    observations = []
    for report in reports:
        slot = report["slot"]
        for reporter, channel, connection, start, start_gpu, end, end_gpu, direction, transport in report["channels"]:
            candidates = []
            local = False
            for identity in identities[slot, reporter]:
                group = members[identity]
                if start not in group or end not in group:
                    continue
                source, target = group[start], group[end]
                if (source["nvml_ordinal"], target["nvml_ordinal"]) != (start_gpu, end_gpu):
                    continue
                source_here = (source["slot"], source["cuda_ordinal"]) == (slot, reporter)
                target_here = (target["slot"], target["cuda_ordinal"]) == (slot, reporter)
                if direction == "send" and not source_here or direction == "receive" and not target_here:
                    continue
                if source["slot"] == target["slot"]:
                    local = True
                else:
                    candidates.append(identity)
            if not transport.startswith("NET/"):
                if candidates and not local:
                    raise ValueError(f"cross-node NCCL data channel used an unexpected transport: {transport}")
                continue
            if direction not in ("send", "receive"):
                raise ValueError(f"NCCL network data channel in slot {slot} lacks a direction: {transport}")
            if not candidates:
                raise ValueError(f"could not assign NCCL {direction} endpoint {start}[{start_gpu}]->"
                                 f"{end}[{end_gpu}] in slot {slot} to a cross-node communicator")
            match = IB_GDR.match(transport)
            hca = report["hcas"].get(match[1]) if match else None
            if hca is None:
                raise ValueError(f"cross-node NCCL data channel lacks IB/GDR or a known HCA in slot {slot}: "
                                 f"{transport}")
            endpoints[slot, direction] += 1
            hcas[slot].add(hca)
            possible = [(identity, channel, connection, start, end) for identity in candidates]
            observations.append(possible)
            for edge in possible:
                peer_endpoints[edge].add((slot, direction))

    if not directions <= endpoints.keys():
        raise ValueError("NCCL cross-node IB/GDR data send and receive were not proven for every node")
    matched = {key: seen for key, seen in peer_endpoints.items()
               if {direction for _, direction in seen} == {"send", "receive"}
               and len({slot for slot, _ in seen}) == 2}
    unmatched = [choices for choices in observations if not any(edge in matched for edge in choices)]
    if unmatched:
        raise ValueError(f"missing peer NCCL send/receive evidence for {len(unmatched)} channel observations")

    # A channel line can match rank numbers in more than one communicator.
    # Count only candidates whose peer emitted the matching endpoint.
    grouped: dict[tuple[str, int], set[tuple[int, str]]] = defaultdict(set)
    for (identity, *_), seen in matched.items():
        grouped[identity].update(seen)
    confirmed = {tuple(sorted((device["slot"], device["cuda_ordinal"]) for device in members[identity].values()))
                 for identity, seen in grouped.items() if directions <= seen}
    if require_world and tuple((slot, lane) for slot in slots for lane in range(width)) not in confirmed:
        raise ValueError("NCCL evidence lacks a bidirectional world communicator")
    if require_replicas:
        missing = [lane for lane in range(width) if tuple((slot, lane) for slot in slots) not in confirmed]
        if missing:
            raise ValueError(f"NCCL evidence lacks bidirectional HSDP replica lanes: {missing}")
    return {
        "passed": True, "nodes": len(reports), "world_size": len(reports) * width,
        "data_transport": "NET/IB/GDRDMA", "matched_cross_node_connections": len(matched),
        "cross_node_endpoints_by_slot_and_direction": {f"{slot}:{direction}": endpoints[slot, direction]
                                                        for slot, direction in sorted(directions)},
        "hcas_by_slot": {str(slot): sorted(values) for slot, values in hcas.items()},
        "communicators": groups,
    }
