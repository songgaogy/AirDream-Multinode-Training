# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""verify_nccl_transport: delegation to airdream_train.core.nccl, gathering and failure reporting."""

from __future__ import annotations

import sys
import types

import pytest

torch = pytest.importorskip("torch")

import _torch_helpers as helpers

from airdream_train.torch.dist import verify_nccl_transport

MODULE = "airdream_train.core.nccl"


@pytest.fixture(scope="module")
def ctx():
    with helpers.world() as context:
        yield context


def _stub(monkeypatch, parse_node_logs):
    stub = types.ModuleType(MODULE)
    stub.parse_node_logs = parse_node_logs
    stub.verify_reports = lambda reports, *, require_world, require_replicas: {
        "passed": True,
        "reports": reports,
        "require_world": require_world,
        "require_replicas": require_replicas,
    }
    monkeypatch.setitem(sys.modules, MODULE, stub)


def test_node_logs_are_parsed_once_per_node_and_verified_by_core(ctx, monkeypatch, tmp_path):
    seen = []

    def parse_node_logs(paths, *, slot, devices):
        seen.append((paths, slot, devices))
        return {"slot": slot, "devices": devices}

    _stub(monkeypatch, parse_node_logs)
    log = tmp_path / "nccl-rank-0.log"
    evidence = verify_nccl_transport(log, parallel="hsdp", pci_bdf="0000:18:00.0")
    assert seen == [([str(log)], 0, {0: "0000:18:00.0"})]
    assert evidence == {
        "passed": True,
        "reports": [{"slot": 0, "devices": {0: "0000:18:00.0"}}],
        "require_world": True,
        "require_replicas": True,
    }


def test_unparsable_log_fails_every_rank(ctx, monkeypatch, tmp_path):
    def parse_node_logs(paths, *, slot, devices):
        raise ValueError("NCCL device ordinal/PCI mismatch")

    _stub(monkeypatch, parse_node_logs)
    with pytest.raises(RuntimeError, match="PCI mismatch"):
        verify_nccl_transport(tmp_path / "missing.log", pci_bdf="0000:18:00.0")


def test_missing_core_api_or_address_is_reported(ctx, monkeypatch, tmp_path):
    _stub(monkeypatch, lambda paths, *, slot, devices: {})
    with pytest.raises(ValueError, match="pci_bdf"):
        verify_nccl_transport(tmp_path / "nccl.log")  # CPU device: no PCI address to derive
    monkeypatch.setitem(sys.modules, MODULE, types.ModuleType(MODULE))
    with pytest.raises(RuntimeError, match="lacks"):
        verify_nccl_transport(tmp_path / "nccl.log", pci_bdf="0000:18:00.0")


def _log(rank: int, transport: str) -> str:
    host, peer = f"gpu0{5 + rank}", 1 - rank
    prefix = f"{host}:1000{rank}:1000{rank} [0] NCCL INFO"
    hcas = " ".join(f"[{index}]mlx5_{index}:1/IB" for index in range(8))
    return (
        "\n".join(
            [
                f"{prefix} NET/IB : Using {hcas} [RO]; OOB bond1:10.10.0.{5 + rank}<0>",
                (
                    f"{prefix} ncclCommInitRankConfig comm 0x55{rank}0 rank {rank} nranks 2 "
                    f"cudaDev 0 nvmlDev 0 busId 18000 commId 0x5a17e9b2c4d10f00 - Init COMPLETE"
                ),
                f"{prefix} Channel 00/0 : {peer}[0] -> {rank}[0] [receive] via {transport}",
                f"{prefix} Channel 00/0 : {rank}[0] -> {peer}[0] [send] via {transport}",
            ]
        )
        + "\n"
    )


@pytest.mark.parametrize("transport", ["NET/IB/0/GDRDMA", "NET/Socket/0"])
def test_real_core_parser_on_two_node_logs(tmp_path, transport):
    nccl = pytest.importorskip(MODULE, reason="airdream_train.core.nccl is not available yet")
    if not all(hasattr(nccl, name) for name in ("parse_node_logs", "verify_reports")):
        pytest.skip("airdream_train.core.nccl does not expose parse_node_logs/verify_reports")
    for rank in range(2):
        (tmp_path / f"nccl-rank-{rank}.log").write_text(_log(rank, transport))
    results = helpers.run_nccl_check(tmp_path, tmp_path / "out")
    if transport.endswith("GDRDMA"):
        assert all("evidence" in result for result in results), results
    else:
        assert all("error" in result for result in results), results
