# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Spawned gloo worlds: DDP 2x1, HSDP 1x2 (shard only) and HSDP 2x2 (replicate x shard)."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

import _torch_helpers as helpers

GEOMETRIES = {"ddp-2x1": ("ddp", 2, 1), "hsdp-1x2": ("hsdp", 2, 2), "hsdp-2x2": ("hsdp", 4, 2)}


@pytest.fixture(scope="module", params=list(GEOMETRIES))
def world(request, tmp_path_factory):
    parallel, size, per_node = GEOMETRIES[request.param]
    if parallel == "hsdp":
        pytest.importorskip("torch.distributed.fsdp", reason="FSDP2 fully_shard is unavailable")
    results = helpers.run_ranks(size, per_node, parallel, tmp_path_factory.mktemp(request.param))
    return parallel, per_node, results


def test_normalization_matches_oracle_on_every_rank(world):
    _, _, results = world
    for rank, result in enumerate(results):
        normalization = result["normalization"]
        assert normalization["close"], f"rank {rank}: max error {normalization['max_error']}"
        assert normalization["global_valid"] == normalization["expected_global"]
    assert results[0]["normalization"]["local_valid"] == 0  # an empty rank still joins the update


def test_parameters_identical_across_ranks(world):
    parallel, per_node, results = world
    assert len({result["normalization"]["fingerprint_full"] for result in results}) == 1
    local = [result["normalization"]["fingerprint_local"] for result in results]
    if parallel == "ddp":
        assert len(set(local)) == 1
    else:  # shards agree across replicas (same local rank on every node) and differ within a node
        for rank, value in enumerate(local):
            assert value == local[rank % per_node]
        assert len(set(local)) == per_node


def test_empty_update_skipped_on_every_rank(world):
    for result in world[2]:
        skip = result["skip"]
        assert skip["unchanged"] and skip["rng_unchanged"] and skip["changed_after"]
        assert (skip["committed"], skip["skipped"]) == (2, 1)


@pytest.mark.parametrize("scenario", ["resume", "resume_empty_first"])
def test_save_restore_continues_bitwise_on_every_rank(world, scenario):
    for result in world[2]:
        resume = result[scenario]
        assert resume["fresh_differs"] and resume["restored_equals_saved"]
        assert resume["resumed_equals"] and resume["lr_equal"]


def test_lagged_stop_vote_agreed_by_every_rank(world):
    assert {tuple(result["stop"]["seen"]) for result in world[2]} == {(None, None, None, 3, 3)}


def test_loans_released_in_order_on_every_rank(world):
    for result in world[2]:
        released = [update for kind, update in result["loans"]["after_close"] if kind == "release"]
        assert sorted(released) == list(range(7)) and released[:5] == list(range(5))


def test_hsdp_setup_restores_replica_agreement(world):
    parallel, per_node, results = world
    if parallel != "hsdp" or len(results) == per_node:
        pytest.skip("needs at least two HSDP replicas")
    assert len({result["replica_sync"]["fingerprint_full"] for result in results}) == 1
    local = [result["replica_sync"]["fingerprint_local"] for result in results]
    assert all(value == local[rank % per_node] for rank, value in enumerate(local))
