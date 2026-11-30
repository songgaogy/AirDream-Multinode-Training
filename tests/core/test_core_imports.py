# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Core, pipeline and datasets import (and run a decode) with torch and JAX blocked."""

from __future__ import annotations

import subprocess
import sys

from fixtures.harness import child_env

SCRIPT = r"""
import importlib, pkgutil, sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {"torch", "jax", "jaxlib", "flax", "optax"}:
            raise ImportError(f"blocked framework import: {name}")
        return None

sys.meta_path.insert(0, Block())
import airdream_train
names = []
for package in ("core", "pipeline", "datasets"):
    module = importlib.import_module(f"airdream_train.{package}")
    for info in pkgutil.walk_packages(module.__path__, module.__name__ + "."):
        importlib.import_module(info.name)
        names.append(info.name)
from airdream_train.datasets import get_format
fmt = get_format("airdream", {"profile": {"height": 8, "width": 8}})
assert fmt.schema()["frames"].shape == (3, 2, 8, 8, 3)
loaded = sorted(name for name in sys.modules if name.split(".")[0] in {"torch", "jax", "jaxlib"})
assert not loaded, loaded
print(len(names))
"""


def test_framework_free_layers_import_with_torch_and_jax_blocked():
    result = subprocess.run([sys.executable, "-c", SCRIPT], capture_output=True, text=True, timeout=120,
                            env=child_env(), check=False)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.strip()) >= 25
