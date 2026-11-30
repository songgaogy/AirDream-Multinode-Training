# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Shared fixtures for the JAX backend tests: a toy masked regression on eight CPU devices."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from airdream_train.pipeline.testing import ArrayConsumer

FEATURES, HIDDEN, OUTPUTS = 8, 16, 4
MICROBATCH, ACCUMULATION = 3, 2

__all__ = ["ACCUMULATION", "MICROBATCH", "consumers", "context", "make_lane", "schema", "toy_training"]


@dataclass(frozen=True)
class Field:
    """Minimal stand-in for ``pipeline.schema.Field``."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    fill: int | float | bool = 0


@dataclass(frozen=True)
class Schema:
    """Minimal stand-in for ``pipeline.schema.SampleSchema``."""

    fields: tuple[Field, ...]


def schema() -> Schema:
    """Features, a uint8 image, targets and a target mask."""
    return Schema((Field("x", (FEATURES,), "float32"), Field("image", (2, 2), "uint8"),
                   Field("y", (OUTPUTS,), "float32"), Field("mask", (OUTPUTS,), "bool")))


def make_lane(update: int, lane: int, *, empty: frozenset[int] = frozenset(), seed: int = 7):
    """One device's update; updates in ``empty`` have no valid targets on any lane."""
    rng = np.random.default_rng([seed, update, lane])
    shape = (ACCUMULATION, MICROBATCH)
    arrays = {
        "x": rng.standard_normal((*shape, FEATURES), dtype=np.float32),
        "image": rng.integers(0, 256, (*shape, 2, 2), dtype=np.uint8),
        "y": rng.standard_normal((*shape, OUTPUTS), dtype=np.float32),
        "mask": rng.random((*shape, OUTPUTS)) < 0.7,
    }
    if update in empty:
        arrays["mask"][:] = False
    elif lane == 1:
        arrays["mask"][:] = False  # an empty local slice still joins the collectives
    counts = (MICROBATCH,) * ACCUMULATION
    return arrays, int(arrays["mask"].sum()), counts


def consumers(lanes: int, *, start: int = 0, empty: frozenset[int] = frozenset(),
              first_lane: int = 0) -> list[ArrayConsumer]:
    """One in-process ring consumer per local lane; global lanes start at ``first_lane``."""
    return [ArrayConsumer(lambda update, lane=lane: make_lane(update, lane, empty=empty), start=start)
            for lane in range(first_lane, first_lane + lanes)]


def context(topology: Any, parallel: str, tmp: Path | None = None, *, seed: int = 11) -> SimpleNamespace:
    """A ``TrainContext`` stand-in built from a topology."""
    return SimpleNamespace(backend="jax", parallel=parallel, schema=schema(), microbatch=MICROBATCH,
                           accumulation=ACCUMULATION, seed=seed, options={}, work_dir=tmp or Path("."),
                           **topology.context_fields())


def toy_training(*, learning_rate: float = 1e-2):
    """A two-layer MLP regression with key-dependent input noise and an aux sum."""
    import jax
    import jax.numpy as jnp

    from airdream_train.jax.trainer import JaxTraining, adamw

    def init_params(key: jax.Array) -> dict[str, jax.Array]:
        first, second = jax.random.split(key)
        return {"w1": jax.random.normal(first, (FEATURES, HIDDEN)) / np.sqrt(FEATURES),
                "b1": jnp.zeros((HIDDEN,)),
                "w2": jax.random.normal(second, (HIDDEN, OUTPUTS)) / np.sqrt(HIDDEN),
                "b2": jnp.full((OUTPUTS,), 0.1)}

    def loss_sum(params: dict[str, jax.Array], batch: dict[str, jax.Array], key: jax.Array):
        image = batch["image"].astype(jnp.float32).mean(axis=(-1, -2), keepdims=False)[..., None] / 255.0
        x = batch["x"] + image + 0.01 * jax.random.normal(key, batch["x"].shape)
        hidden = jnp.tanh(x @ params["w1"] + params["b1"])
        residual = jnp.where(batch["mask"], hidden @ params["w2"] + params["b2"] - batch["y"], 0.0)
        return jnp.sum(jnp.square(residual)), {"rows": jnp.sum(batch["mask"].any(axis=-1), dtype=jnp.float32)}

    return JaxTraining(init_params=init_params, loss_sum=loss_sum, optimizer=adamw(learning_rate))
