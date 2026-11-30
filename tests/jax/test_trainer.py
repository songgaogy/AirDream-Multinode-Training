# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Compute-and-select, empty updates, DDP/HSDP agreement, late metrics and the built-in AdamW."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

import jax.numpy as jnp
from jax import lax
from jax_support import consumers, context, make_lane, toy_training

from airdream_train.jax.dist import batch_sharding, count_sharding, single_process_topology
from airdream_train.jax.trainer import JaxTrainer, JaxTraining, adamw

pytestmark = pytest.mark.skipif(jax.device_count() < 8, reason="needs eight host-platform devices")

EMPTY = frozenset({1})


def _trainer(nodes: int, parallel: str, **kwargs) -> JaxTrainer:
    topology = single_process_topology(nodes=nodes)
    return JaxTrainer(context(topology, parallel), toy_training(), consumers(8, empty=EMPTY), **kwargs)


def _host(tree) -> list[bytes]:
    return [np.asarray(leaf).tobytes() for leaf in jax.tree.leaves(tree)]


def _device_batch(trainer: JaxTrainer, update: int):
    lanes = [make_lane(update, lane, empty=EMPTY) for lane in range(8)]
    batch = {name: jax.device_put(np.concatenate([arrays[name] for arrays, _, _ in lanes], axis=1),
                                  batch_sharding(trainer.mesh)) for name in trainer.layout}
    counts = jax.device_put(np.asarray([valid for _, valid, _ in lanes], np.int32), count_sharding(trainer.mesh))
    return batch, counts


@pytest.mark.parametrize(("nodes", "parallel"), [(1, "ddp"), (2, "hsdp")])
def test_compute_and_select_equals_cond_bitwise(nodes: int, parallel: str) -> None:
    trainer = _trainer(nodes, parallel)
    try:
        def reference(state, batch, counts):
            # The whole-step conditional the trainer avoids: commit by dividing by the exact count.
            return lax.cond(jnp.sum(counts) > 0,
                            lambda s: trainer._propose(s, batch, counts, guard=False)[0], lambda s: s, state)

        batch_shardings = {name: batch_sharding(trainer.mesh) for name in trainer.layout}
        conditional = jax.jit(reference, out_shardings=trainer.state_shardings,
                              in_shardings=(trainer.state_shardings, batch_shardings, count_sharding(trainer.mesh)))
        for update in range(3):
            expected = conditional(trainer.programs["snapshot"](trainer.state), *_device_batch(trainer, update))
            trainer.step(update)
            assert _host(trainer.state) == _host(expected), f"update {update} differs from lax.cond"
    finally:
        trainer.close()


@pytest.mark.parametrize(("nodes", "parallel"), [(1, "ddp"), (2, "hsdp")])
def test_empty_update_leaves_state_unchanged(nodes: int, parallel: str) -> None:
    trainer = _trainer(nodes, parallel, metrics_interval=1)
    try:
        trainer.step(0)
        trainer.boundary()
        before = {part: _host(trainer.state[part]) for part in ("params", "opt", "step", "prng")}
        fingerprint = trainer.fingerprint()
        assert trainer.metrics()["committed"] and trainer.metrics()["optimizer_step"] == 1
        trainer.step(1)  # globally empty: every lane has zero valid targets
        trainer.boundary()
        after = trainer.metrics()
        for part, values in before.items():
            assert _host(trainer.state[part]) == values, f"{part} changed on an empty update"
        assert trainer.fingerprint() == fingerprint
        assert after == {**after, "update": 1, "committed": False, "valid_targets": 0, "loss": 0.0,
                         "optimizer_step": 1}
        trainer.step(2)
        trainer.boundary()
        assert trainer.metrics()["optimizer_step"] == 2 and trainer.fingerprint() != fingerprint
    finally:
        trainer.close()


def test_ddp_and_hsdp_agree_within_fp32_tolerance() -> None:
    """Same data, seed and steps: reduction order differs, so compare with atol 1e-6, rtol 1e-5."""
    results = {}
    for nodes, parallel in ((1, "ddp"), (1, "hsdp"), (2, "hsdp"), (2, "ddp")):
        trainer = _trainer(nodes, parallel, metrics_interval=1)
        try:
            if parallel == "hsdp":
                assert any("fsdp" in tuple(spec) for spec in jax.tree.leaves(trainer.param_specs))
            for update in range(4):
                trainer.step(update)
            trainer.boundary()
            results[nodes, parallel] = (jax.tree.map(np.asarray, trainer.state), trainer.metrics())
        finally:
            trainer.close()
    reference_state, reference_metrics = results[1, "ddp"]
    for key, (state, metrics) in results.items():
        assert int(state["step"]) == int(reference_state["step"]) == 3, key
        assert np.array_equal(state["prng"], reference_state["prng"]), key
        assert metrics["valid_targets"] == reference_metrics["valid_targets"], key
        np.testing.assert_allclose(metrics["loss"], reference_metrics["loss"], rtol=1e-5, atol=1e-6)
        for ours, theirs in zip(jax.tree.leaves(state), jax.tree.leaves(reference_state), strict=True):
            np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-6, err_msg=str(key))


def test_metrics_are_read_one_interval_late() -> None:
    trainer = _trainer(1, "ddp", metrics_interval=2)
    try:
        trainer.step(0)
        trainer.step(1)  # saved for reading, nothing read yet
        assert trainer.metrics() == {}
        trainer.step(2)
        trainer.step(3)  # reads update 1 in the background
        trainer._late._inflight.result()
        assert trainer.metrics()["update"] == 1
        trainer.boundary()
        late = trainer.metrics()
        assert late["update"] == 3 and late["optimizer_step"] == 3 and isinstance(late["loss"], float)
        assert late["rows"] > 0 and late["input_wait_s"] >= 0
    finally:
        trainer.close()


def test_short_run_reports_metrics_at_the_boundary() -> None:
    trainer = _trainer(1, "ddp", metrics_interval=10)
    try:
        for update in range(3):  # fewer updates than one interval
            trainer.step(update)
        assert trainer.metrics() == {}
        trainer.boundary()
        tail = trainer.metrics()
        assert tail["update"] == 2 and isinstance(tail["loss"], float) and tail["rows"] > 0
    finally:
        trainer.close()


def test_adamw_matches_numpy() -> None:
    optimizer = adamw(1e-2, weight_decay=0.1, decay_mask=lambda params: {"a": True, "b": False})
    params = {"a": jnp.asarray([1.0, -2.0, 3.0]), "b": jnp.asarray([0.5])}
    grads = {"a": jnp.asarray([0.1, 0.0, -0.3]), "b": jnp.asarray([2.0])}
    state = optimizer.init(params)
    for step in range(1, 3):
        updates, state = optimizer.update(grads, state, params)
        params = jax.tree.map(jnp.add, params, updates)
    m = {key: (1 - 0.9**2) * np.asarray(value) for key, value in grads.items()}  # constant gradient
    v = {key: (1 - 0.95**2) * np.square(np.asarray(value)) for key, value in grads.items()}
    assert int(state["count"]) == step == 2
    for key in grads:
        np.testing.assert_allclose(np.asarray(state["mu"][key]), m[key], rtol=1e-6)
        np.testing.assert_allclose(np.asarray(state["nu"][key]), v[key], rtol=1e-6)


def test_wide_integer_fields_are_rejected_without_x64() -> None:
    topology = single_process_topology()
    ctx = context(topology, "ddp")
    ctx.schema = type(ctx.schema)((*ctx.schema.fields, type(ctx.schema.fields[0])("ns", (2,), "int64", -1)))
    with pytest.raises(ValueError, match="jax_enable_x64"):
        JaxTrainer(ctx, toy_training(), consumers(8))
    training = toy_training()
    training = JaxTraining(training.init_params, training.loss_sum, training.optimizer,
                           fields=("x", "image", "y", "mask"))
    JaxTrainer(ctx, training, consumers(8)).close()


def test_param_spec_must_use_the_fsdp_axis_only() -> None:
    topology = single_process_topology()
    training = toy_training()
    training.param_spec = lambda path, leaf: jax.sharding.PartitionSpec("replica")
    with pytest.raises(ValueError, match="'fsdp' only"):
        JaxTrainer(context(topology, "hsdp"), training, consumers(8))
