# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""The wheel builds with ``python -m build``, installs into a fresh uv venv without torch or JAX, and runs."""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def installed(tmp_path_factory) -> Path:
    if importlib.util.find_spec("build") is None or shutil.which("uv") is None:
        pytest.skip("python -m build and uv are required")
    root = tmp_path_factory.mktemp("wheel")
    tree = root / "tree"
    tree.mkdir()
    for name in ("pyproject.toml", "README.md", "LICENSE"):
        shutil.copyfile(REPO / name, tree / name)
    shutil.copytree(REPO / "src", tree / "src", ignore=shutil.ignore_patterns("__pycache__", "*.egg-info"))
    built = subprocess.run([sys.executable, "-m", "build", "--wheel", "--no-isolation", "--outdir", str(root / "dist"),
                            str(tree)], capture_output=True, text=True, check=False)
    assert built.returncode == 0, built.stdout + built.stderr
    wheel, = (root / "dist").glob("airdream_train-*.whl")
    venv = root / "venv"
    created = subprocess.run(["uv", "venv", str(venv), "--python", sys.executable], capture_output=True, text=True,
                             check=False)
    assert created.returncode == 0, created.stderr
    install = subprocess.run(["uv", "pip", "install", "--python", str(venv / "bin" / "python"), "--offline",
                              str(wheel)], capture_output=True, text=True, check=False)
    if install.returncode != 0:
        install = subprocess.run(["uv", "pip", "install", "--python", str(venv / "bin" / "python"), str(wheel)],
                                 capture_output=True, text=True, check=False)
    assert install.returncode == 0, install.stdout + install.stderr
    return venv


def test_import_without_torch_or_jax(installed):
    probe = ("import sys, airdream_train, airdream_train.config, airdream_train.context\n"
             "import airdream_train.launch.cli, airdream_train.launch.node, airdream_train.launch.worker\n"
             "import airdream_train.launch.package, airdream_train.launch.status, airdream_train.datasets\n"
             "assert 'torch' not in sys.modules and 'jax' not in sys.modules\n"
             "print(airdream_train.generator_tag())\n")
    result = subprocess.run([str(installed / "bin" / "python"), "-I", "-c", probe], capture_output=True, text=True,
                            cwd=installed, check=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("airdream-train ")
    missing = subprocess.run([str(installed / "bin" / "python"), "-I", "-c", "import torch"], capture_output=True,
                             check=False)
    assert missing.returncode != 0                                   # a fresh venv: no torch, no JAX


def test_console_script_and_packaged_presets(installed, tmp_path):
    script = installed / "bin" / "airdream-train"
    help_text = subprocess.run([str(script), "--help"], capture_output=True, text=True, check=False)
    assert help_text.returncode == 0 and "init,index,plan,package,submit,local,status" in help_text.stdout
    for preset in ("airdream-torch", "airdream-jax", "tarsamples-torch"):
        target = tmp_path / preset
        result = subprocess.run([str(script), "init", str(target), "--preset", preset], capture_output=True,
                                text=True, check=False)
        assert result.returncode == 0, result.stderr
        assert (target / "run.toml").is_file() and (target / "train.py").is_file()
    plan = subprocess.run([str(script), "plan"], cwd=tmp_path / "tarsamples-torch", capture_output=True, text=True,
                          check=False)
    assert plan.returncode == 0, plan.stdout + plan.stderr
    assert "#SBATCH --signal=USR1@" in plan.stdout and "Rule check passed" in plan.stdout


@pytest.mark.parametrize(("preset", "example"), [("airdream-torch", "airdream_torch"), ("airdream-jax", "airdream_jax"),
                                                 ("tarsamples-torch", "tarsamples_torch")])
def test_packaged_presets_equal_the_examples(preset, example):
    presets = REPO / "src" / "airdream_train" / "launch" / "templates" / "presets" / preset
    source = REPO / "examples" / example
    names = sorted(path.relative_to(presets).as_posix() for path in presets.rglob("*")
                   if path.is_file() and "__pycache__" not in path.parts)
    assert names and all((source / name).read_bytes() == (presets / name).read_bytes() for name in names), names
