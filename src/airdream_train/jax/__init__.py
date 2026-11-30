# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""JAX backend: multi-controller mesh, device feed, AOT compilation, trainer and checkpoints.

Attributes load lazily, so ``airdream_train.jax.compile.configure_compilation`` can run before
JAX itself is imported. Nothing outside this subpackage imports JAX.
"""

from __future__ import annotations

import importlib
from typing import Any

__all__ = [
    "AdamW",
    "JaxDeviceFeed",
    "JaxTopology",
    "JaxTrainer",
    "JaxTraining",
    "adamw",
    "configure_compilation",
    "initialize",
    "single_process_topology",
]

_EXPORTS = {
    "AdamW": "trainer", "JaxTrainer": "trainer", "JaxTraining": "trainer", "adamw": "trainer",
    "JaxDeviceFeed": "feed", "JaxTopology": "dist", "initialize": "dist", "single_process_topology": "dist",
    "configure_compilation": "compile",
}


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{module}", __name__), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
