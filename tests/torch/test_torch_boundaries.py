# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Import boundaries: torch stays inside airdream_train.torch and loads only on first use."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "airdream_train"
FRAMEWORK_FREE = ("core", "pipeline", "datasets")


def test_backend_package_is_lazy():
    code = (
        "import sys, airdream_train, airdream_train.torch as backend\n"
        "assert 'torch' not in sys.modules, 'importing the backend package loaded torch'\n"
        "backend.TorchOptions\n"
        "assert 'torch' in sys.modules\n"
        "assert all(getattr(backend, name) is not None for name in backend.__all__)\n"
    )
    environment = {**os.environ, "PYTHONPATH": str(PACKAGE.parent)}
    subprocess.run([sys.executable, "-c", code], check=True, env=environment, timeout=120)


def _imports(path: Path) -> list[str]:
    names = []
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, ast.Import):
            names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                parts = path.relative_to(PACKAGE.parent).with_suffix("").parts[: -node.level]
                module = ".".join((*parts, module) if module else parts)
            names.append(module)
            names.extend(f"{module}.{alias.name}" for alias in node.names)
    return names


def test_framework_free_layers_never_import_the_backend():
    sources = [path for layer in FRAMEWORK_FREE for path in (PACKAGE / layer).rglob("*.py")]
    sources += [path for path in PACKAGE.glob("*.py")]
    offenders = {
        str(path.relative_to(PACKAGE)): name
        for path in sources
        for name in _imports(path)
        if name.split(".")[0] in ("torch", "jax") or name.startswith("airdream_train.torch")
    }
    assert offenders == {}


def test_backend_sources_carry_the_header():
    header = (
        "# SPDX-License-Identifier: MIT\n"
        "# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.\n"
    )
    for path in (PACKAGE / "torch").glob("*.py"):
        assert path.read_text().startswith(header), path
