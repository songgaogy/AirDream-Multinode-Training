# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Tiny JAX entry point of the launch tests: linear regression on ``x -> y`` (every sample counts once)."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from airdream_train.jax.trainer import JaxTraining, adamw

__all__ = ["build_training"]


def build_training(ctx: Any) -> JaxTraining:
    """Model, masked loss SUM and optimizer for the launch tests."""
    shapes = {field.name: tuple(field.shape) for field in ctx.schema.fields}
    features, targets = shapes["x"][0], shapes["y"][0]

    def init_params(key: jax.Array) -> dict[str, jax.Array]:
        return {"w": 0.1 * jax.random.normal(key, (features, targets), jnp.float32),
                "b": jnp.zeros((targets,), jnp.float32)}

    def loss_sum(params: Any, batch: dict[str, jax.Array], key: jax.Array) -> tuple[jax.Array, dict]:
        del key
        prediction = batch["x"] @ params["w"] + params["b"]
        return jnp.sum(jnp.square(prediction - batch["y"])), {}

    return JaxTraining(init_params=init_params, loss_sum=loss_sum,
                       optimizer=adamw(0.05, weight_decay=0.0), fields=("x", "y"))
