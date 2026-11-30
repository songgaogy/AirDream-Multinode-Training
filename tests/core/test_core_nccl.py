# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""NCCL transport verification on synthetic INFO logs: IB/GDR passes, Socket or plain IB fails."""

from __future__ import annotations

import pytest

from airdream_train.core.nccl import parse_node_logs, pci_number, verify_reports

BUSES = {0: "0000:0e:00.0", 1: "0000:13:00.0"}


def _comm(pointer, rank, nranks, ordinal, uid):
    return (f"gpu:1:1 [{ordinal}] NCCL INFO ncclCommInitRank comm {pointer} rank {rank} nranks {nranks} "
            f"cudaDev {ordinal} nvmlDev {ordinal} busId {pci_number(BUSES[ordinal]):x} commId {uid} - Init COMPLETE")


def _channel(ordinal, channel, src, src_gpu, dst, dst_gpu, direction, transport):
    return (f"gpu:1:1 [{ordinal}] NCCL INFO Channel {channel:02d}/0 : {src}[{src_gpu}] -> {dst}[{dst_gpu}] "
            f"[{direction}] via {transport}")


def _write_logs(root, transport="NET/IB/0/GDRDMA"):
    """Two nodes, two GPUs each, one world communicator; ranks 1 and 3 exchange over the network."""
    reports = []
    for slot in range(2):
        lines = ["gpu:1:1 [0] NCCL INFO NET/IB : Using [0]mlx5_0:1/IB [1]mlx5_1:1/IB ; OOB bond1:10.0.0.1<0>"]
        for ordinal in range(2):
            lines.append(_comm(f"0x{slot}{ordinal}", 2 * slot + ordinal, 4, ordinal, "0xabc"))
        lines.append(_channel(0, 0, 2 * slot, 0, 2 * slot + 1, 1, "send", "P2P/CUMEM"))
        if slot == 0:
            lines.append(_channel(1, 0, 1, 1, 2, 0, "send", transport))
            lines.append(_channel(0, 0, 3, 1, 0, 0, "receive", transport))
        else:
            lines.append(_channel(0, 0, 1, 1, 2, 0, "receive", transport))
            lines.append(_channel(1, 0, 3, 1, 0, 0, "send", transport))
        path = root / f"node-{slot}.log"
        path.write_text("\n".join(lines) + "\n")
        reports.append(parse_node_logs([path], slot=slot, devices=BUSES))
    return reports


def test_cross_node_ib_gdr_channels_verify(tmp_path):
    reports = _write_logs(tmp_path)
    verdict = verify_reports(reports, require_world=True)
    assert verdict["passed"] and verdict["nodes"] == 2 and verdict["world_size"] == 4
    assert verdict["hcas_by_slot"] == {"0": ["mlx5_0:1"], "1": ["mlx5_0:1"]}
    assert verdict["cross_node_endpoints_by_slot_and_direction"] == {
        "0:receive": 1, "0:send": 1, "1:receive": 1, "1:send": 1}


@pytest.mark.parametrize("transport", ["NET/Socket/0", "NET/IB/0"])
def test_socket_or_ib_without_gdr_fails(tmp_path, transport):
    with pytest.raises(ValueError, match="lacks IB/GDR"):
        verify_reports(_write_logs(tmp_path, transport))


def test_missing_peer_evidence_and_device_mismatch_fail(tmp_path):
    reports = _write_logs(tmp_path)
    reports[1]["channels"] = [edge for edge in reports[1]["channels"] if edge[7] != "receive"]
    with pytest.raises(ValueError, match="send and receive were not proven"):
        verify_reports(reports)
    with pytest.raises(ValueError, match="ordinal/PCI mismatch"):
        parse_node_logs([tmp_path / "node-0.log"], slot=0, devices={0: BUSES[1], 1: BUSES[0]})
    single = parse_node_logs([tmp_path / "node-0.log"], slot=0, devices=BUSES)
    single["communicators"] = [(uid, 2, rank % 2, ordinal, nvml) for uid, _, rank, ordinal, nvml in
                               single["communicators"]]
    assert verify_reports([single])["data_transport"] == "intra-node"
