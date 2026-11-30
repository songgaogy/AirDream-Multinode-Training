# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""AOT executables: stable identity through the persistent cache, export/install and agreement."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

jax = pytest.importorskip("jax")

from airdream_train.jax.compile import (
    cache_manifest,
    configure_compilation,
    export_cache,
    install_cache,
    verify_agreement,
)

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1] / "src"


def _environment(**extra: str) -> dict[str, str]:
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith(("JAX_", "XLA_")) and key != "CUBLAS_WORKSPACE_CONFIG"}
    environment.update({"JAX_PLATFORMS": "cpu", "XLA_FLAGS": "--xla_force_host_platform_device_count=8",
                        "PYTHONPATH": os.pathsep.join([str(SOURCE), str(HERE)]), **extra})
    return environment


def _child(*args: str) -> dict:
    completed = subprocess.run([sys.executable, str(HERE / "compile_child.py"), *args], env=_environment(),
                               capture_output=True, text=True, timeout=600, check=False)
    assert completed.returncode == 0, completed.stderr[-4000:]
    return json.loads(completed.stdout.strip().splitlines()[-1])


def test_identity_is_stable_across_fresh_processes_with_the_cache(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    first = _child(str(cache))
    entries = cache_manifest(cache)
    assert first["misses"] >= 4 and entries
    second = _child(str(cache))
    assert second["hits"] >= 4 and second["misses"] == 0
    assert cache_manifest(cache) == entries
    assert second["identity"] == first["identity"] and second["fingerprint"] == first["fingerprint"]
    for program in ("init", "propose", "select", "snapshot"):
        assert len(first["identity"]["programs"][program]["optimized_hlo_sha256"]) == 64

    exported = tmp_path / "exported"
    digest = export_cache(cache, exported)
    staged = _child(str(tmp_path / "staged"), str(exported), digest)
    assert staged["installed"] == digest and staged["misses"] == 0
    assert staged["identity"] == first["identity"]


def test_install_verifies_the_manifest(tmp_path: Path) -> None:
    cache = tmp_path / "cache"
    cache.mkdir()
    entry = cache / f"jit_update-{'a' * 64}-cache"
    entry.write_bytes(b"compiled")
    digest = export_cache(cache, tmp_path / "exported")
    with pytest.raises(ValueError, match="pinned SHA-256"):
        install_cache(tmp_path / "exported", tmp_path / "wrong", expected_manifest_sha256="0" * 64)
    (tmp_path / "exported" / entry.name).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="differ from their manifest"):
        install_cache(tmp_path / "exported", tmp_path / "tampered", expected_manifest_sha256=digest)
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match="no compiled"):
        export_cache(tmp_path / "empty", tmp_path / "again")


def test_configuration_policy_and_conflicts(tmp_path: Path) -> None:
    script = (
        "import json, sys; from airdream_train.jax.compile import configure_compilation as c;"
        "print(json.dumps(c(sys.argv[1], nodes=int(sys.argv[2]), deterministic_ops=sys.argv[3] == '1')))"
    )

    def run(nodes: int, deterministic: bool, **extra: str) -> subprocess.CompletedProcess:
        environment = _environment(**extra)
        environment.pop("JAX_PLATFORMS")
        return subprocess.run([sys.executable, "-c", script, str(tmp_path / "cache"), str(nodes),
                               "1" if deterministic else "0"],
                              env=environment, capture_output=True, text=True, check=False)

    shared = json.loads(run(3, False).stdout)
    assert "--xla_gpu_shard_autotuning=false" in shared["xla_flags"] and not shared["shard_autotuning"]
    assert shared["environment"]["JAX_SHARE_BINARY_BETWEEN_HOSTS"] == "true"
    single = json.loads(run(1, False).stdout)
    assert not any(flag.startswith("--xla_gpu") for flag in single["xla_flags"])
    deterministic = json.loads(run(2, True).stdout)
    assert "--xla_gpu_deterministic_ops=true" in deterministic["xla_flags"]
    conflict = run(2, False, XLA_FLAGS="--xla_gpu_autotune_level=0")
    assert conflict.returncode != 0 and "conflict" in conflict.stderr
    with pytest.raises(RuntimeError, match="before importing JAX"):
        configure_compilation(tmp_path / "unused", platform="cpu")


def test_single_host_agreement_requires_hlo_digests() -> None:
    good = {"programs": {"update": {"optimized_hlo_sha256": "f" * 64}}, "sha256": "x"}
    assert verify_agreement(good, namespace="unit")["hosts_agreed"] == 1
    with pytest.raises(RuntimeError, match="mismatch"):
        verify_agreement({"programs": {"update": {"optimized_hlo_sha256": None}}}, namespace="unit")


def test_package_imports_jax_lazily_and_never_torch() -> None:
    script = ("import sys, airdream_train.jax as backend, airdream_train.jax.compile;"
              "assert 'jax' not in sys.modules, 'jax imported before configuration';"
              "backend.JaxTrainer; import airdream_train.jax.checkpoint, airdream_train.jax.feed;"
              "assert 'jax' in sys.modules and 'torch' not in sys.modules")
    completed = subprocess.run([sys.executable, "-c", script], env=_environment(), capture_output=True,
                               text=True, check=False)
    assert completed.returncode == 0, completed.stderr[-2000:]
