# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""The AirDream PyTorch example: both profiles train through TorchTrainer; run.toml parses."""

from __future__ import annotations

import importlib.util
import math
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import _torch_helpers as helpers

from airdream_train.pipeline.testing import ArrayConsumer
from airdream_train.torch.trainer import FROZEN_GEOMETRY, TorchTrainer

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "airdream_torch"


def _load_example():
    spec = importlib.util.spec_from_file_location("airdream_torch_example", EXAMPLE / "train.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


example = _load_example()


def _schema(frame: int) -> SimpleNamespace:
    shapes = {
        "frames": ((3, 2, frame, frame, 3), "uint8"),
        "observation_mask": ((3, 2), "bool"),
        "observation_ns": ((3, 2), "int64"),
        "state": ((34,), "float32"),
        "state_mask": ((34,), "bool"),
        "actions": ((16, 34), "float32"),
        "action_mask": ((16, 34), "bool"),
    }
    return SimpleNamespace(
        fields=tuple(
            SimpleNamespace(name=name, shape=shape, dtype=dtype) for name, (shape, dtype) in shapes.items()
        )
    )


def _airdream_data(schema, accumulation: int, microbatch: int):
    def make(update: int):
        rng = np.random.default_rng([3, update])
        arrays = {}
        for field in schema.fields:
            shape = (accumulation, microbatch, *field.shape)
            if field.dtype == "uint8":
                arrays[field.name] = rng.integers(0, 256, shape, dtype=np.uint8)
            elif field.dtype == "bool":
                arrays[field.name] = rng.random(shape) < 0.8
            elif field.dtype == "int64":
                arrays[field.name] = rng.integers(0, 10**9, shape, dtype=np.int64)
            else:
                arrays[field.name] = rng.standard_normal(shape, dtype=np.float32)
        return arrays, int(arrays["action_mask"].sum()), (microbatch,) * accumulation

    return make


@pytest.fixture(scope="module")
def ctx():
    with helpers.world() as context:
        yield context


@pytest.mark.parametrize(
    ("frame", "options"),
    [
        (28, {"profile": "policy", "width": 32, "depth": 2, "heads": 4}),
        (
            32,
            {
                "profile": "vision",
                "patch": 16,
                "vision_width": 32,
                "vision_depth": 1,
                "vision_heads": 4,
                "width": 32,
                "depth": 1,
                "heads": 4,
                "activation_checkpointing": "full",
                "warmup_updates": 2,
            },
        ),
    ],
    ids=["policy", "vision-tiny"],
)
def test_profiles_train(ctx, frame, options):
    context = replace(ctx, schema=_schema(frame), options=options, accumulation=2, microbatch=2)
    training = example.build_training(context)
    initial = {name: value.detach().clone() for name, value in training.model.named_parameters()}
    trainer = TorchTrainer(context, training, [ArrayConsumer(_airdream_data(context.schema, 2, 2))])
    try:
        for update in range(2):
            trainer.step(update)
        metrics = trainer.metrics(flush=True)
        changed = any(
            not torch.equal(initial[name.removeprefix("module.")], value)
            for name, value in trainer.model.named_parameters()
        )
    finally:
        trainer.close()
    assert metrics["committed"] == 2 and math.isfinite(metrics["loss"]) and changed


def test_vision_reference_is_vit_b16_class():
    with torch.device("meta"):
        model = example.VisionPolicy(views=6, frame_size=224, state_dim=34, horizon=16, action_dim=34)
    vision = sum(parameter.numel() for parameter in model.vision_blocks.parameters())
    policy = sum(parameter.numel() for parameter in model.blocks.parameters())
    assert model.grid == 14 and 80e6 < vision < 90e6 and 290e6 < policy < 310e6


def test_rejects_unknown_options(ctx):
    for options in ({"profile": "resnet"}, {"activation_checkpointing": "vision"}, {"adamw": "lion"}):
        with pytest.raises(ValueError):
            example.build_training(replace(ctx, schema=_schema(28), options=options))


def test_run_toml_carries_the_frozen_geometry():
    from airdream_train.config import RunConfig

    config = RunConfig.load(EXAMPLE / "run.toml")
    geometry = {"parallel": config.train.parallel, "microbatch": config.train.microbatch,
                "accumulation": config.train.accumulation, "seed": config.run.seed}
    assert geometry == {key: FROZEN_GEOMETRY[key] for key in geometry}
    assert config.model["profile"] in ("policy", "vision")
    assert config.torch["reshard_after_forward"] is False
