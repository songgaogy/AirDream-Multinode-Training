# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""The AirDream JAX example trains on a reduced AirDream schema with both profiles."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jax_support import Field, Schema

from airdream_train.jax.dist import single_process_topology
from airdream_train.jax.trainer import JaxTrainer
from airdream_train.pipeline.testing import ArrayConsumer

pytestmark = pytest.mark.skipif(jax.device_count() < 8, reason="needs eight host-platform devices")

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "airdream_jax" / "train.py"
CAMERAS, HISTORY, SIZE, STATE, HORIZON, ACTION = 2, 2, 32, 6, 4, 6
TINY_VISION = {"profile": "vision", "vision_width": 32, "vision_depth": 1, "vision_heads": 2,
               "policy_width": 32, "policy_depth": 1, "policy_heads": 2, "compute_dtype": "float32"}


def _example():
    spec = importlib.util.spec_from_file_location("airdream_jax_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _schema() -> Schema:
    return Schema((
        Field("frames", (CAMERAS, HISTORY, SIZE, SIZE, 3), "uint8"),
        Field("observation_mask", (CAMERAS, HISTORY), "bool"),
        Field("observation_ns", (CAMERAS, HISTORY), "int64", -1),
        Field("state", (STATE,), "float32"), Field("state_mask", (STATE,), "bool"),
        Field("actions", (HORIZON, ACTION), "float32"), Field("action_mask", (HORIZON, ACTION), "bool"),
    ))


def _lane(update: int, lane: int, microbatch: int, accumulation: int):
    rng = np.random.default_rng([update, lane])
    rows = (accumulation, microbatch)
    arrays = {
        "frames": rng.integers(0, 256, (*rows, CAMERAS, HISTORY, SIZE, SIZE, 3), dtype=np.uint8),
        "observation_mask": rng.random((*rows, CAMERAS, HISTORY)) < 0.9,
        "observation_ns": np.full((*rows, CAMERAS, HISTORY), -1, np.int64),
        "state": rng.standard_normal((*rows, STATE), dtype=np.float32),
        "state_mask": np.ones((*rows, STATE), bool),
        "actions": rng.standard_normal((*rows, HORIZON, ACTION), dtype=np.float32),
        "action_mask": rng.random((*rows, HORIZON, ACTION)) < 0.8,
    }
    return arrays, int(arrays["action_mask"].sum()), (microbatch,) * accumulation


@pytest.mark.parametrize(("parallel", "options"), [("hsdp", {}), ("ddp", {}), ("hsdp", TINY_VISION)])
def test_example_trains(parallel: str, options: dict) -> None:
    topology = single_process_topology()
    ctx = SimpleNamespace(backend="jax", parallel=parallel, schema=_schema(), microbatch=2, accumulation=2,
                          seed=3, options=options, work_dir=Path("."), **topology.context_fields())
    training = _example().build_training(ctx)
    lanes = [ArrayConsumer(lambda update, lane=lane: _lane(update, lane, 2, 2)) for lane in range(8)]
    with JaxTrainer(ctx, training, lanes, metrics_interval=1) as trainer:
        if parallel == "hsdp":
            assert any("fsdp" in tuple(spec) for spec in jax.tree.leaves(trainer.param_specs))
        for update in range(2):
            trainer.step(update)
        trainer.boundary()
        metrics = trainer.metrics()
    assert metrics["optimizer_step"] == 2 and np.isfinite(metrics["loss"]) and metrics["loss"] > 0
    assert "observation_ns" not in trainer.layout


def test_reference_vision_geometry() -> None:
    topology = single_process_topology()
    schema = Schema(tuple(Field(field.name, (3, 2, 224, 224, 3) if field.name == "frames" else
                                (3, 2) if field.name.startswith("observation") else
                                (16, 34) if field.name.startswith("action") else (34,), field.dtype, field.fill)
                          for field in _schema().fields))
    ctx = SimpleNamespace(parallel="hsdp", schema=schema, options={"profile": "vision"}, mesh=topology.mesh)
    training = _example().build_training(ctx)
    params = jax.eval_shape(training.init_params, jax.random.PRNGKey(0))
    count = sum(leaf.size for leaf in jax.tree.leaves(params))
    assert 380e6 < count < 400e6  # ViT-B/16 (86 M) plus the 24 x 1024 policy (302 M)
    assert len(params["vision_blocks"]) == 12 and len(params["blocks"]) == 24
