# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Tiny PyTorch entry point for the TAR samples example: linear regression on ``x -> y``.

Batches arrive as device tensors ``x`` ``(B, 16)`` and ``y`` ``(B, 4)``. ``loss_sum`` returns the
SUM of squared errors over the microbatch; every sample counts once, and the library divides by
the global sample count.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from airdream_train.torch import TorchTraining, TrainContext

__all__ = ["build_training", "squared_error"]


def squared_error(model: nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Masked loss SUM of one microbatch (here every row is valid)."""
    prediction = model(batch["x"]).float()
    return torch.sum(torch.square(prediction - batch["y"]))


def build_training(ctx: TrainContext) -> TorchTraining:
    """Model on ``ctx.device``, optimizer factory and loss; ``[model]`` options are ``ctx.options``."""
    shapes = {field.name: tuple(field.shape) for field in ctx.schema.fields}
    model = nn.Linear(shapes["x"][0], shapes["y"][0]).to(ctx.device)
    lr = float(ctx.options.get("lr", 0.05))

    def optimizer(parameters: Iterable[nn.Parameter]) -> torch.optim.Optimizer:
        return torch.optim.AdamW(parameters, lr=lr, weight_decay=0.0)

    return TorchTraining(model=model, optimizer=optimizer, loss_sum=squared_error)
