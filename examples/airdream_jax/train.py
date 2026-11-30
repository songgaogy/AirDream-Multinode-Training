# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""AirDream policy pretraining with the JAX backend: edit ``build_training`` for your model.

The library calls ``build_training(ctx)`` once per node after the hybrid mesh exists, and owns
everything else: staging, sampling, the device feed, loss normalization, compilation,
checkpoints and launch. ``ctx.options`` is the ``[model]`` table of ``run.toml``.

Two models are provided:

- ``profile = "policy"`` (default): a small transformer over a coarse pixel grid of every
  camera frame, the robot state and learned action queries. Cheap enough for CPU smoke runs.
- ``profile = "vision"``: the ViT-B/16-class reference used to qualify the template. One shared
  ViT-B/16 encodes every full 224x224 frame; a 24-layer, 1024-wide policy transformer reads the
  frame tokens, the state token and 16 action queries. Its defaults are the frozen production
  configuration: bf16 compute, fp32 LayerNorm, default attention, full activation checkpointing.

``loss_sum`` returns the masked SUM of squared action errors over one device's microbatch; the
trainer divides the global sum by the global count of valid targets. Parameters are fp32; the
model casts them to ``compute_dtype`` inside each layer.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
from jax import lax
from jax.sharding import PartitionSpec

from airdream_train.jax.trainer import JaxTraining, adamw

__all__ = ["DEFAULTS", "FIELDS", "build_training"]

# Fields copied to the device. observation_ns is int64 and unused by these models.
FIELDS = ("frames", "observation_mask", "state", "state_mask", "actions", "action_mask")

DEFAULTS: dict[str, Any] = {
    "profile": "policy",          # "policy" | "vision"
    "learning_rate": 1e-4,        # AdamW: b1 0.9, b2 0.95, eps 1e-8, weight decay 0.01
    "weight_decay": 0.01,
    "compute_dtype": "bfloat16",  # "bfloat16" | "float32"
    "attention": "default",       # "default" | "cudnn" (GPU only)
    "bf16_layernorm": False,
    "checkpointing": "auto",      # "auto" (full for vision, none for policy) | "full" | "none" | "dots_saveable"
    # policy profile
    "grid": 7, "width": 256, "depth": 4, "heads": 4,
    # vision profile (ViT-B/16 encoder and policy transformer)
    "patch": 16, "vision_width": 768, "vision_depth": 12, "vision_heads": 12,
    "policy_width": 1024, "policy_depth": 24, "policy_heads": 16,
}


def build_training(ctx: Any) -> JaxTraining:
    """Return the model, masked loss and optimizer for this run."""
    options = {**DEFAULTS, **dict(ctx.options or {})}
    unknown = sorted(set(options) - set(DEFAULTS))
    if unknown:
        raise ValueError(f"unknown [model] options {unknown}")
    shapes = {field.name: tuple(field.shape) for field in ctx.schema.fields}
    missing = [name for name in FIELDS if name not in shapes]
    if missing:
        raise ValueError(f"the AirDream schema lacks {missing}")
    if options["profile"] == "vision":
        init_params, predict = _vision(shapes, options)
    elif options["profile"] == "policy":
        init_params, predict = _policy(shapes, options)
    else:
        raise ValueError(f"unknown profile {options['profile']!r}")

    def loss_sum(params: Any, batch: dict[str, jax.Array], key: jax.Array) -> tuple[jax.Array, dict]:
        del key  # these models are deterministic; use the key for dropout or augmentation
        prediction = predict(params, batch).astype(jnp.float32)
        residual = jnp.where(batch["action_mask"], prediction - batch["actions"], 0.0)
        return jnp.sum(jnp.square(residual)), {"absolute_error_sum": jnp.sum(jnp.abs(residual))}

    fsdp = ctx.mesh.shape["fsdp"]
    return JaxTraining(
        init_params=init_params, loss_sum=loss_sum,
        optimizer=adamw(options["learning_rate"], weight_decay=options["weight_decay"]),
        param_spec=_shard_first_divisible(fsdp) if ctx.parallel == "hsdp" else None,
        fields=FIELDS,
    )


# ------------------------------------------------------------------------------------ models


def _policy(shapes: dict[str, tuple[int, ...]], options: dict[str, Any]) -> tuple[Callable, Callable]:
    """A small transformer over a ``grid x grid`` pixel subsample of every frame."""
    cameras, history, height, width_px, channels = shapes["frames"]
    frames, grid = cameras * history, options["grid"]
    if min(height, width_px) < grid:
        raise ValueError(f"frame size {height}x{width_px} is smaller than grid {grid}")
    stride_h, stride_w = height // grid, width_px // grid
    width, depth, heads = options["width"], options["depth"], options["heads"]
    (state_dim,), (horizon, action_dim) = shapes["state"], shapes["actions"]
    layers = _Layers(options, checkpoint=options["checkpointing"] in ("full", "dots_saveable"))
    pixels = grid * grid * channels

    def init_params(key: jax.Array) -> dict[str, Any]:
        keys = iter(jax.random.split(key, 6 + depth))
        return {
            "encoder": _linear(next(keys), pixels, width), "state": _linear(next(keys), state_dim, width),
            "views": _embedding(next(keys), (frames, width)), "queries": _embedding(next(keys), (horizon, width)),
            "blocks": tuple(_block(next(keys), width) for _ in range(depth)),
            "head_norm": _norm(width), "head": _linear(next(keys), width, action_dim),
        }

    def predict(params: dict[str, Any], batch: dict[str, jax.Array]) -> jax.Array:
        anchors = batch["frames"].shape[0]
        sample = batch["frames"][:, :, :, stride_h // 2::stride_h, stride_w // 2::stride_w, :][:, :, :, :grid, :grid]
        images = layers.linear(sample.reshape(anchors, frames, pixels).astype(jnp.float32) / 255.0,
                               params["encoder"]) + params["views"].astype(layers.dtype)
        tokens = _policy_tokens(layers, params, batch, images, horizon)
        tokens = layers.encode(tokens, params["blocks"], heads)
        return layers.linear(layers.norm(tokens[:, -horizon:], params["head_norm"]), params["head"])

    return init_params, predict


def _vision(shapes: dict[str, tuple[int, ...]], options: dict[str, Any]) -> tuple[Callable, Callable]:
    """ViT-B/16-class reference: one shared encoder over every full frame plus a policy transformer."""
    cameras, history, height, width_px, channels = shapes["frames"]
    frames, patch = cameras * history, options["patch"]
    if height % patch or width_px % patch:
        raise ValueError(f"frame size {height}x{width_px} is not a multiple of patch {patch}")
    grid_h, grid_w = height // patch, width_px // patch
    patches, patch_dim = grid_h * grid_w, patch * patch * channels
    vision, vision_depth, vision_heads = options["vision_width"], options["vision_depth"], options["vision_heads"]
    width, depth, heads = options["policy_width"], options["policy_depth"], options["policy_heads"]
    (state_dim,), (horizon, action_dim) = shapes["state"], shapes["actions"]
    checkpointing = options["checkpointing"]
    if checkpointing == "auto":
        checkpointing = "full"
    layers = _Layers(options, checkpoint=checkpointing in ("full", "dots_saveable"))

    def init_params(key: jax.Array) -> dict[str, Any]:
        keys = iter(jax.random.split(key, 9 + vision_depth + depth))
        return {
            "patch": _linear(next(keys), patch_dim, vision, bias=True),
            "class_token": _embedding(next(keys), (1, vision)),
            "patch_positions": _embedding(next(keys), (patches + 1, vision)),
            "vision_blocks": tuple(_block(next(keys), vision) for _ in range(vision_depth)),
            "vision_norm": _norm(vision), "image": _linear(next(keys), vision, width, bias=True),
            "state": _linear(next(keys), state_dim, width), "views": _embedding(next(keys), (frames, width)),
            "queries": _embedding(next(keys), (horizon, width)),
            "blocks": tuple(_block(next(keys), width) for _ in range(depth)),
            "head_norm": _norm(width), "head": _linear(next(keys), width, action_dim),
        }

    def predict(params: dict[str, Any], batch: dict[str, jax.Array]) -> jax.Array:
        anchors = batch["frames"].shape[0]
        pixels = batch["frames"].reshape(-1, grid_h, patch, grid_w, patch, channels)
        pixels = pixels.transpose(0, 1, 3, 2, 4, 5).reshape(-1, patches, patch_dim)
        visual = layers.linear(pixels.astype(jnp.float32) / 255.0, params["patch"])
        cls = jnp.broadcast_to(params["class_token"].astype(layers.dtype), (visual.shape[0], 1, vision))
        visual = jnp.concatenate((cls, visual), axis=1) + params["patch_positions"].astype(layers.dtype)
        visual = layers.encode(visual, params["vision_blocks"], vision_heads)
        images = layers.linear(layers.norm(visual[:, 0], params["vision_norm"]), params["image"])
        images = images.reshape(anchors, frames, width) + params["views"].astype(layers.dtype)
        tokens = _policy_tokens(layers, params, batch, images, horizon)
        tokens = layers.encode(tokens, params["blocks"], heads)
        return layers.linear(layers.norm(tokens[:, -horizon:], params["head_norm"]), params["head"])

    return init_params, predict


def _policy_tokens(layers: _Layers, params: dict[str, Any], batch: dict[str, jax.Array], images: jax.Array,
                   horizon: int) -> jax.Array:
    """Masked frame tokens, one clipped state token and the action queries."""
    anchors, frames, width = images.shape
    images = jnp.where(batch["observation_mask"].reshape(anchors, frames, 1), images, 0)
    state = jnp.clip(jnp.where(batch["state_mask"], batch["state"], 0), -10, 10)
    queries = jnp.broadcast_to(params["queries"].astype(layers.dtype), (anchors, horizon, width))
    return jnp.concatenate((images, layers.linear(state, params["state"])[:, None, :], queries), axis=1)


class _Layers:
    """Pre-norm transformer layers in ``compute_dtype`` with optional rematerialization."""

    def __init__(self, options: dict[str, Any], *, checkpoint: bool) -> None:
        self.dtype = jnp.dtype(options["compute_dtype"])
        self.norm_dtype = self.dtype if options["bf16_layernorm"] else jnp.float32
        self.attention = None if options["attention"] == "default" else options["attention"]
        self.checkpoint = checkpoint
        self.policy = (jax.checkpoint_policies.dots_saveable if options["checkpointing"] == "dots_saveable"
                       else None)

    def linear(self, x: jax.Array, layer: dict[str, jax.Array]) -> jax.Array:
        y = x.astype(self.dtype) @ layer["weight"].astype(self.dtype)
        return y + layer["bias"].astype(self.dtype) if "bias" in layer else y

    def norm(self, x: jax.Array, layer: dict[str, jax.Array]) -> jax.Array:
        x = x.astype(self.norm_dtype)
        centered = x - jnp.mean(x, axis=-1, keepdims=True)
        scale = lax.rsqrt(jnp.mean(jnp.square(centered), axis=-1, keepdims=True) + 1e-5)
        out = centered * scale * layer["weight"].astype(self.norm_dtype) + layer["bias"].astype(self.norm_dtype)
        return out.astype(self.dtype)

    def block(self, tokens: jax.Array, params: dict[str, Any], heads: int) -> jax.Array:
        samples, sequence, width = tokens.shape
        qkv = self.linear(self.norm(tokens, params["attention_norm"]), params["qkv"])
        query, key, value = jnp.moveaxis(qkv.reshape(samples, sequence, 3, heads, width // heads), 2, 0)
        attended = _attention(query, key, value, self.attention)
        tokens = tokens + self.linear(attended.reshape(samples, sequence, width), params["project"])
        expanded = self.linear(self.norm(tokens, params["feedforward_norm"]), params["expand"])
        return tokens + self.linear(jax.nn.gelu(expanded, approximate=True), params["contract"])

    def encode(self, tokens: jax.Array, blocks: tuple[dict[str, Any], ...], heads: int) -> jax.Array:
        def forward(x: jax.Array, p: dict[str, Any]) -> jax.Array:
            return self.block(x, p, heads)

        if self.checkpoint:
            forward = jax.checkpoint(forward, prevent_cse=True, policy=self.policy)
        for params in blocks:
            tokens = forward(tokens, params)
        return tokens


def _attention(query: jax.Array, key: jax.Array, value: jax.Array, implementation: str | None) -> jax.Array:
    if implementation != "cudnn" or not (query.shape[1] % 2 or key.shape[1] % 2):
        return jax.nn.dot_product_attention(query, key, value, implementation=implementation)
    # JAX 0.6.2's cuDNN training rule needs even lengths; the length mask excludes the padding.
    q_pad, kv_pad = query.shape[1] % 2, key.shape[1] % 2

    def pad(x: jax.Array, count: int) -> jax.Array:
        return jnp.pad(x, ((0, 0), (0, count), (0, 0), (0, 0)))

    attended = jax.nn.dot_product_attention(
        pad(query, q_pad), pad(key, kv_pad), pad(value, kv_pad), implementation="cudnn",
        query_seq_lengths=jnp.full((query.shape[0],), query.shape[1], jnp.int32),
        key_value_seq_lengths=jnp.full((key.shape[0],), key.shape[1], jnp.int32))
    return attended[:, :query.shape[1]]


# ------------------------------------------------------------------------ initialization


def _linear(key: jax.Array, fan_in: int, fan_out: int, *, bias: bool = False) -> dict[str, jax.Array]:
    limit = 1 / math.sqrt(fan_in)
    layer = {"weight": jax.random.uniform(key, (fan_in, fan_out), jnp.float32, -limit, limit)}
    if bias:
        layer["bias"] = jnp.zeros((fan_out,), jnp.float32)
    return layer


def _embedding(key: jax.Array, shape: tuple[int, ...]) -> jax.Array:
    return 0.02 * jax.random.normal(key, shape, jnp.float32)


def _norm(width: int) -> dict[str, jax.Array]:
    return {"weight": jnp.ones((width,), jnp.float32), "bias": jnp.zeros((width,), jnp.float32)}


def _block(key: jax.Array, width: int) -> dict[str, Any]:
    keys = jax.random.split(key, 4)
    return {"attention_norm": _norm(width), "qkv": _linear(keys[0], width, 3 * width),
            "project": _linear(keys[1], width, width), "feedforward_norm": _norm(width),
            "expand": _linear(keys[2], width, 4 * width), "contract": _linear(keys[3], 4 * width, width)}


def _shard_first_divisible(fsdp: int) -> Callable[[tuple, Any], PartitionSpec]:
    """HSDP rule of the reference: shard the first dimension divisible by the node's GPU count."""
    def spec(_path: tuple, leaf: Any) -> PartitionSpec:
        for axis, extent in enumerate(leaf.shape):
            if fsdp > 1 and extent % fsdp == 0:
                return PartitionSpec(*(None,) * axis, "fsdp")
        return PartitionSpec()

    return spec
