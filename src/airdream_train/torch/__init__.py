# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""PyTorch backend: distributed setup, device feed, DCP checkpoints and the trainer.

Names are resolved lazily, so ``import airdream_train.torch`` itself does not import torch;
the first attribute access loads the defining module (and torch). Nothing outside this
subpackage imports it.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "DistInfo": "dist",
    "build_mesh": "dist",
    "init_distributed": "dist",
    "new_gloo_group": "dist",
    "shutdown": "dist",
    "verify_nccl_transport": "dist",
    "wrap_model": "dist",
    "ReadyUpdate": "feed",
    "TorchDeviceFeed": "feed",
    "TorchUpdateCounts": "feed",
    "UpdateCounts": "feed",
    "FROZEN_GEOMETRY": "trainer",
    "TorchOptions": "trainer",
    "TorchTrainer": "trainer",
    "TorchTraining": "trainer",
    "TrainContext": "trainer",
    "init_context": "trainer",
    "seed_everything": "trainer",
}

__all__ = [
    "FROZEN_GEOMETRY",
    "DistInfo",
    "ReadyUpdate",
    "TorchDeviceFeed",
    "TorchOptions",
    "TorchTrainer",
    "TorchTraining",
    "TorchUpdateCounts",
    "TrainContext",
    "UpdateCounts",
    "build_mesh",
    "init_context",
    "init_distributed",
    "new_gloo_group",
    "seed_everything",
    "shutdown",
    "verify_nccl_transport",
    "wrap_model",
]


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{module}"), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
