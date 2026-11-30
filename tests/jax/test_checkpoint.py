# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Replica-0 checkpoints: exact resume, independent snapshots, repartitioning and verification."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

jax = pytest.importorskip("jax")

from jax_support import consumers, context, toy_training

from airdream_train.jax.checkpoint import (
    INDEX_FILE,
    CheckpointFormatError,
    read_index,
    restore_replica_zero,
    slot_directories,
)
from airdream_train.jax.dist import single_process_topology
from airdream_train.jax.trainer import JaxTrainer

pytestmark = pytest.mark.skipif(jax.device_count() < 8, reason="needs eight host-platform devices")

EMPTY = frozenset({3})


def _trainer(nodes: int, parallel: str, *, start: int = 0) -> JaxTrainer:
    topology = single_process_topology(nodes=nodes)
    return JaxTrainer(context(topology, parallel), toy_training(), consumers(8, start=start, empty=EMPTY),
                      metrics_interval=1)


def _uninterrupted(nodes: int, parallel: str, updates: int) -> str:
    with _trainer(nodes, parallel) as trainer:
        for update in range(updates):
            trainer.step(update)
        return trainer.fingerprint()


@pytest.mark.parametrize(("nodes", "parallel"), [(1, "ddp"), (2, "hsdp")])
def test_save_restore_next_update_equals_uninterrupted(tmp_path: Path, nodes: int, parallel: str) -> None:
    generation = tmp_path / "generation-2"
    with _trainer(nodes, parallel) as trainer:
        for update in range(3):
            trainer.step(update)
        trainer.boundary()
        saved_fingerprint = trainer.fingerprint()
        gate = threading.Event()
        write = trainer._checkpointer._write
        trainer._checkpointer._write = lambda *args, **kwargs: (gate.wait(), write(*args, **kwargs))[1]
        future = trainer.save(generation, 2)
        for update in range(3, 6):  # donate the live state before the snapshot is written
            trainer.step(update)
        trainer.boundary()
        gate.set()
        index = future.result()
        assert index["metadata"]["update"] == 2 and index["metadata"]["optimizer_step"] == 3
        continued = trainer.fingerprint()
    with _trainer(nodes, parallel, start=3) as resumed:
        metadata = resumed.restore(generation)
        assert metadata["update"] == 2 and metadata["parallel"] == parallel
        assert resumed.fingerprint() == saved_fingerprint
        for update in range(3, 6):
            resumed.step(update)
        assert resumed.fingerprint() == continued == _uninterrupted(nodes, parallel, 6)


def test_replica_zero_writer_and_restore_onto_another_layout(tmp_path: Path) -> None:
    with _trainer(2, "hsdp") as trainer:
        trainer.step(0)
        trainer.save(tmp_path / "g", 0).result()
        fingerprint = trainer.fingerprint()
        sharded = {path for path, spec in zip(
            [jax.tree_util.keystr(p) for p, _ in jax.tree_util.tree_leaves_with_path(trainer.state)],
            jax.tree.leaves(trainer.state_specs), strict=True) if "fsdp" in tuple(spec)}
    (slot,) = slot_directories(tmp_path / "g")
    index = read_index(slot)
    for leaf in index["leaves"]:
        # Replica 0 holds a complete copy: one file per distinct shard, never a replica-1 duplicate.
        assert len(leaf["shards"]) == (4 if leaf["path"] in sharded else 1), leaf["path"]
    assert sum(1 for path in slot.iterdir() if path.suffix == ".bin") == sum(
        len(leaf["shards"]) for leaf in index["leaves"])
    with _trainer(1, "ddp", start=1) as other:
        other.restore(tmp_path / "g")
        assert other.fingerprint() == fingerprint
        other.step(1)


def test_corrupt_or_incompatible_generations_are_rejected(tmp_path: Path) -> None:
    with _trainer(1, "hsdp") as trainer:
        trainer.step(0)
        trainer.save(tmp_path / "g", 0).result()
        template = trainer._template
    slot = tmp_path / "g" / "slot-0"
    index = json.loads((slot / INDEX_FILE).read_text())
    victim = slot / index["leaves"][0]["shards"][0]["file"]
    data = bytearray(victim.read_bytes())
    data[0] ^= 0xFF
    victim.chmod(0o600)
    victim.write_bytes(bytes(data))
    with pytest.raises(CheckpointFormatError, match="SHA-256"):
        restore_replica_zero(template, [slot])
    data[0] ^= 0xFF
    victim.write_bytes(bytes(data))
    restore_replica_zero(template, [slot])
    wrong = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct((*leaf.shape, 1), leaf.dtype, sharding=leaf.sharding)
                         if leaf.ndim == 0 else leaf, template)
    with pytest.raises(CheckpointFormatError, match="differs from the target"):
        restore_replica_zero(wrong, [slot])
    (tmp_path / "g" / "slot-2").mkdir()
    with pytest.raises(CheckpointFormatError, match="contiguous"):
        slot_directories(tmp_path / "g")
