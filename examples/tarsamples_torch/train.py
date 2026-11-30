# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Level 2a training entry point: a small masked regression MLP over TAR-sample shards.

Batches hold the fields of ``[data.options] schema`` as device tensors with a leading
microbatch dimension: ``x`` ``(B, 16)``, ``y`` ``(B, 4)``, ``mask`` ``(B, 4)``. The TAR-sample
format counts one valid target per sample, so the library divides the masked loss SUM by the
global number of samples in the update. ``ctx.options`` is the ``[model]`` table.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from airdream_train.torch import TorchTraining, TrainContext

__all__ = ["Regressor", "build_training", "masked_squared_error"]


class Regressor(nn.Module):
    """``depth`` hidden layers of ``width`` units with GELU."""

    def __init__(self, features: int, outputs: int, *, width: int = 64, depth: int = 2) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        size = features
        for _ in range(depth):
            layers += [nn.Linear(size, width), nn.GELU()]
            size = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(size, outputs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def masked_squared_error(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Masked SUM of squared errors; masked targets contribute nothing."""
    residual = torch.where(batch["mask"], model(batch["x"]).float() - batch["y"], 0.0)
    return residual.square().sum()


def build_training(ctx: TrainContext) -> TorchTraining:
    """Model on ``ctx.device``, AdamW and the masked loss."""
    options = dict(ctx.options)
    shapes = {field.name: tuple(field.shape) for field in ctx.schema.fields}
    model = Regressor(shapes["x"][0], shapes["y"][0], width=options.get("width", 64), depth=options.get("depth", 2))

    def optimizer(parameters: Iterable[nn.Parameter]) -> torch.optim.Optimizer:
        return torch.optim.AdamW(parameters, lr=options.get("lr", 1e-3), weight_decay=options.get("weight_decay", 0.0))

    return TorchTraining(model=model.to(ctx.device), optimizer=optimizer, loss_sum=masked_squared_error,
                         shard_modules=lambda root: tuple(layer for layer in root.body if isinstance(layer, nn.Linear)))
