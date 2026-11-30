# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Editable AirDream training entry point for the PyTorch backend: ``build_training(ctx)``.

The library calls ``build_training(ctx)`` once per rank, after it has seeded every rank
identically, and owns everything around the model: input rings, device copies, loss
normalization, DDP/HSDP wrapping, checkpoints and resume. Replace the model, the loss or the
optimizer here. ``ctx.options`` is the ``[model]`` table of ``run.toml``:

    profile = "policy"   small default policy over strided frame subsamples (fast to iterate)
              "vision"   ViT-B/16-class frame encoder over every full frame plus a 24-layer
                         policy transformer (the frozen production reference profile)
    lr, weight_decay, adamw ("scalar" | "foreach" | "fused"), warmup_updates
    activation_checkpointing ("none" | "vision" | "full"), width / depth / heads overrides

Batches arrive as device tensors with the AirDream schema: ``frames`` uint8
``(B, cameras, history, H, W, 3)``, ``observation_mask`` ``(B, cameras, history)``, ``state`` and
``state_mask`` ``(B, S)``, ``actions`` and ``action_mask`` ``(B, horizon, A)``, ``observation_ns``.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch
from torch import nn
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.nn.functional import scaled_dot_product_attention

from airdream_train.torch import TorchTraining, TrainContext

__all__ = ["SmallPolicy", "TransformerBlock", "VisionPolicy", "build_training", "masked_squared_error"]


class TransformerBlock(nn.Module):
    """Pre-norm self-attention and MLP block (PyTorch SDPA picks the attention kernel)."""

    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        if width % heads:
            raise ValueError(f"width {width} is not divisible by {heads} heads")
        self.heads = heads
        self.attention_norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.project = nn.Linear(width, width, bias=False)
        self.feedforward = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, 4 * width, bias=False),
            nn.GELU(approximate="tanh"),
            nn.Linear(4 * width, width, bias=False),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        samples, sequence, width = tokens.shape
        qkv = self.qkv(self.attention_norm(tokens))
        query, key, value = qkv.reshape(samples, sequence, 3, self.heads, width // self.heads).unbind(2)
        attended = scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        )
        tokens = tokens + self.project(attended.transpose(1, 2).reshape(samples, sequence, width))
        return tokens + self.feedforward(tokens)


def _blocks(width: int, heads: int, depth: int, checkpoint: bool) -> nn.ModuleList:
    layers: list[nn.Module] = [TransformerBlock(width, heads) for _ in range(depth)]
    if checkpoint:
        layers = [checkpoint_wrapper(layer, preserve_rng_state=False) for layer in layers]
    return nn.ModuleList(layers)


def _policy_tokens(
    module: nn.Module, images: torch.Tensor, batch: Mapping[str, torch.Tensor]
) -> torch.Tensor:
    """Masked view tokens, one state token and the learned action queries."""
    images = images.masked_fill(~batch["observation_mask"].flatten(1).unsqueeze(-1), 0)
    state = batch["state"].masked_fill(~batch["state_mask"], 0).clamp(-10, 10)
    state_token = module.state(state.to(images.dtype)).unsqueeze(1)
    queries = module.action_queries.to(images.dtype).expand(images.shape[0], -1, -1)
    return torch.cat((images, state_token, queries), dim=1)


class SmallPolicy(nn.Module):
    """Encode a strided ``grid x grid`` subsample of every view, then predict the action horizon."""

    def __init__(
        self,
        *,
        views: int,
        state_dim: int,
        horizon: int,
        action_dim: int,
        grid: int = 7,
        width: int = 256,
        depth: int = 4,
        heads: int = 4,
        checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.grid, self.horizon, self.action_dim = grid, horizon, action_dim
        self.encoder = nn.Linear(grid * grid * 3, width)
        self.view_positions = nn.Parameter(torch.zeros(views, width))
        self.state = nn.Linear(state_dim, width)
        self.action_queries = nn.Parameter(torch.zeros(horizon, width))
        self.blocks = _blocks(width, heads, depth, checkpoint)
        self.action_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, action_dim))
        nn.init.normal_(self.view_positions, std=0.02)
        nn.init.normal_(self.action_queries, std=0.02)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        frames = batch["frames"]
        stride = frames.shape[-3] // self.grid
        pixels = frames[..., stride // 2 :: stride, stride // 2 :: stride, :][
            ..., : self.grid, : self.grid, :
        ]
        pixels = pixels.flatten(1, 2).flatten(2)  # (B, views, grid * grid * 3)
        tokens = _policy_tokens(self, self.encoder(pixels.float() * (1 / 255.0)) + self.view_positions, batch)
        for block in self.blocks:
            tokens = block(tokens)
        return self.action_head(tokens[:, -self.horizon :])


class VisionPolicy(nn.Module):
    """Shared ViT-B/16-class encoder over each full frame, then a policy transformer (about 300 M params)."""

    def __init__(
        self,
        *,
        views: int,
        frame_size: int,
        state_dim: int,
        horizon: int,
        action_dim: int,
        patch: int = 16,
        vision_width: int = 768,
        vision_depth: int = 12,
        vision_heads: int = 12,
        width: int = 1024,
        depth: int = 24,
        heads: int = 16,
        checkpointing: str = "none",
    ) -> None:
        super().__init__()
        if frame_size % patch:
            raise ValueError(f"frame size {frame_size} is not a multiple of the {patch}-pixel patch")
        self.patch, self.grid, self.horizon = patch, frame_size // patch, horizon
        self.vision_width, self.width, self.views = vision_width, width, views
        self.patch_embed = nn.Linear(3 * patch * patch, vision_width)
        self.class_token = nn.Parameter(torch.empty(1, vision_width))
        self.patch_positions = nn.Parameter(torch.empty(self.grid * self.grid + 1, vision_width))
        self.vision_blocks = _blocks(
            vision_width, vision_heads, vision_depth, checkpointing in ("full", "vision")
        )
        self.vision_norm = nn.LayerNorm(vision_width)
        self.image = nn.Linear(vision_width, width)
        self.view_positions = nn.Parameter(torch.empty(views, width))
        self.state = nn.Linear(state_dim, width)
        self.action_queries = nn.Parameter(torch.empty(horizon, width))
        self.blocks = _blocks(width, heads, depth, checkpointing == "full")
        self.action_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, action_dim))
        for parameter in (self.class_token, self.patch_positions, self.view_positions, self.action_queries):
            nn.init.normal_(parameter, std=0.02)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
        frames = batch["frames"]
        anchors, grid, patch = frames.shape[0], self.grid, self.patch
        patches = frames.reshape(-1, grid, patch, grid, patch, 3).permute(0, 1, 3, 2, 4, 5)
        visual = self.patch_embed(patches.reshape(-1, grid * grid, 3 * patch * patch).float() * (1 / 255.0))
        class_tokens = self.class_token.to(visual.dtype).expand(visual.shape[0], 1, self.vision_width)
        visual = torch.cat((class_tokens, visual), dim=1) + self.patch_positions.to(visual.dtype)
        for block in self.vision_blocks:
            visual = block(visual)
        images = self.image(self.vision_norm(visual[:, 0])).reshape(anchors, self.views, self.width)
        tokens = _policy_tokens(self, images + self.view_positions.to(images.dtype), batch)
        for block in self.blocks:
            tokens = block(tokens)
        return self.action_head(tokens[:, -self.horizon :])


def masked_squared_error(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Masked SUM of squared action errors; the library divides by the global valid-target count."""
    predictions = model(batch)
    residual = torch.where(batch["action_mask"], predictions.float() - batch["actions"].float(), 0.0)
    return residual.square().sum()


def _shapes(ctx: TrainContext) -> dict[str, tuple[int, ...]]:
    return {field.name: tuple(field.shape) for field in ctx.schema.fields}


def build_training(ctx: TrainContext) -> TorchTraining:
    """Return the model on ``ctx.device``, optimizer and scheduler factories and the masked loss sum."""
    options: dict[str, Any] = dict(ctx.options)
    shapes = _shapes(ctx)
    cameras, history, height, width_px, _ = shapes["frames"]
    horizon, action_dim = shapes["actions"]
    common = {
        "views": cameras * history,
        "state_dim": shapes["state"][0],
        "horizon": horizon,
        "action_dim": action_dim,
    }
    checkpointing = options.get("activation_checkpointing", "none")
    if checkpointing not in ("none", "vision", "full"):
        raise ValueError(f"unknown activation_checkpointing {checkpointing!r}")
    profile = options.get("profile", "policy")
    if profile == "policy":
        if checkpointing == "vision":
            raise ValueError("activation_checkpointing = 'vision' needs the vision profile")
        model: nn.Module = SmallPolicy(
            **common,
            grid=options.get("grid", 7),
            width=options.get("width", 256),
            depth=options.get("depth", 4),
            heads=options.get("heads", 4),
            checkpoint=checkpointing == "full",
        )
    elif profile == "vision":
        if height != width_px:
            raise ValueError("the vision profile expects square frames")
        sizes = {
            name: options[name]
            for name in ("patch", "vision_width", "vision_depth", "vision_heads", "width", "depth", "heads")
            if name in options
        }
        model = VisionPolicy(**common, frame_size=height, checkpointing=checkpointing, **sizes)
    else:
        raise ValueError(f"unknown model profile {profile!r}; expected 'policy' or 'vision'")

    adamw = options.get("adamw", "scalar")
    if adamw not in ("scalar", "foreach", "fused"):
        raise ValueError(f"unknown AdamW implementation {adamw!r}")

    def optimizer(parameters: Iterable[nn.Parameter]) -> torch.optim.Optimizer:
        return torch.optim.AdamW(
            parameters,
            lr=options.get("lr", 1e-4),
            betas=tuple(options.get("betas", (0.9, 0.95))),
            weight_decay=options.get("weight_decay", 0.01),
            foreach=adamw == "foreach",
            fused=adamw == "fused",
        )

    warmup = int(options.get("warmup_updates", 0))
    scheduler = None
    if warmup > 0:

        def scheduler(opt: torch.optim.Optimizer) -> Any:
            return torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / warmup))

    def shard_modules(root: nn.Module) -> tuple[nn.Module, ...]:
        return (*getattr(root, "vision_blocks", ()), *root.blocks)

    return TorchTraining(
        model=model.to(ctx.device),
        optimizer=optimizer,
        loss_sum=masked_squared_error,
        shard_modules=shard_modules,
        scheduler=scheduler,
    )
