# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""One ahead-of-time executable per program, shared by every host and agreed before collectives.

``configure_compilation`` must run before JAX is imported. It points JAX's persistent compilation
cache at node-local scratch, optionally installs a cache staged with the environment, and fixes
the XLA autotuning policy so every host runs the same kernels: with JAX's host-0 executable
sharing, host 0 compiles and autotunes, and sharded autotuning is disabled on multi-node runs.
``aot_compile`` lowers and compiles with explicit input and output shardings, and
``verify_agreement`` compares every host's executable identity through the coordinator's
key-value store, failing before the first update collective on any mismatch.

This module imports JAX only inside functions, so it can be imported first.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shlex
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .._signature import GENERATOR

__all__ = [
    "CompiledProgram",
    "aot_compile",
    "cache_manifest",
    "configure_compilation",
    "executable_identity",
    "export_cache",
    "identity_digest",
    "install_cache",
    "program_identity",
    "verify_agreement",
]

MANIFEST = "manifest.json"
CACHE_LIMIT_BYTES = 128 * 1024**2  # bounded mirror and export budget
_CACHE_ENTRY = re.compile(r"[A-Za-z0-9_.-]+-[0-9a-f]{64}-cache\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_CHUNK = 1024**2
_TIMEOUT_MS = 90_000
_CONTROLLED_FLAGS = frozenset({
    "--xla_gpu_deterministic_ops", "--xla_gpu_autotune_level", "--xla_gpu_shard_autotuning",
    "--xla_gpu_load_autotune_results_from", "--xla_gpu_dump_autotune_results_to",
})


def configure_compilation(cache_dir: str | os.PathLike, *, nodes: int = 1, deterministic_ops: bool = False,
                          platform: str = "cuda", import_from: str | os.PathLike | None = None,
                          expected_manifest_sha256: str | None = None,
                          device_memory_fraction: float = 0.90) -> dict[str, Any]:
    """Set the JAX and XLA environment before JAX is imported; return the settings record.

    ``deterministic_ops=False`` (the frozen production setting) keeps XLA's default GPU autotuning
    and disables sharded autotuning when ``nodes > 1``, so the executable-producing host tunes every
    fusion. ``deterministic_ops=True`` adds ``--xla_gpu_deterministic_ops=true``, which also skips
    fused-GEMM autotuning and is several times slower for the vision reference. ``import_from``
    names a cache exported by ``export_cache`` and staged with the environment; it is installed
    into an empty ``cache_dir`` after verifying its manifest.
    """
    if "jax" in sys.modules:
        raise RuntimeError("configure JAX compilation before importing JAX")
    if platform not in ("cuda", "cpu"):
        raise ValueError("platform must be 'cuda' or 'cpu'")
    if nodes < 1 or not 0 < device_memory_fraction <= 1:
        raise ValueError("invalid node count or device memory fraction")
    platforms = os.environ.setdefault("JAX_PLATFORMS", platform)
    if platforms != platform:
        raise ValueError(f"JAX_PLATFORMS={platforms!r} conflicts with platform {platform!r}")
    cache = Path(cache_dir).absolute()
    cache.mkdir(parents=True, exist_ok=True)
    installed = None
    if import_from is not None and not any(cache.glob("*-cache")):
        installed = install_cache(import_from, cache, expected_manifest_sha256=expected_manifest_sha256)
    flags = shlex.split(os.environ.get("XLA_FLAGS", ""))
    policy = None
    if platform == "cuda":
        if deterministic_ops:
            policy = "--xla_gpu_deterministic_ops=true"
        elif nodes > 1:
            # JAX compiles on host 0 and shares the binary, so host 0 must tune every GEMM fusion.
            policy = "--xla_gpu_shard_autotuning=false"
    if any(flag.split("=", 1)[0] in _CONTROLLED_FLAGS and flag != policy for flag in flags):
        raise ValueError("inherited XLA_FLAGS conflict with the shared autotuning policy")
    if policy is not None and policy not in flags:
        flags.append(policy)
    os.environ["XLA_FLAGS"] = shlex.join(flags)
    environment = {
        "JAX_COMPILATION_CACHE_DIR": str(cache),
        "JAX_ENABLE_COMPILATION_CACHE": "true",
        "JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS": "0",
        "JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES": "-1",
        "JAX_RAISE_PERSISTENT_CACHE_ERRORS": "true",
        "JAX_PERSISTENT_CACHE_ENABLE_XLA_CACHES": "none",
    }
    if platform == "cuda":
        workspace = os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if workspace != ":4096:8":
            raise ValueError("CUBLAS_WORKSPACE_CONFIG conflicts with deterministic cuBLAS launches")
        os.environ.pop("XLA_PYTHON_CLIENT_MEM_FRACTION", None)
        environment.update({
            "JAX_SHARE_BINARY_BETWEEN_HOSTS": "true" if nodes > 1 else "false",
            "JAX_SHARE_BINARY_BETWEEN_HOSTS_TIMEOUT_MS": "240000",
            "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
            "XLA_CLIENT_MEM_FRACTION": f"{device_memory_fraction:.2f}",
        })
    os.environ.update(environment)
    return {
        "generator": GENERATOR, "platform": platform, "nodes": nodes, "xla_flags": flags,
        "deterministic_ops": deterministic_ops, "autotune_level": "XLA default",
        "shard_autotuning": not (platform == "cuda" and nodes > 1 and not deterministic_ops),
        "cache_directory": str(cache), "installed_cache": installed, "environment": environment,
    }


def cache_manifest(directory: str | os.PathLike, *, limit_bytes: int = CACHE_LIMIT_BYTES) -> list[list[Any]]:
    """``[name, size, sha256]`` for each compiled entry in a cache directory, sorted by name."""
    manifest = []
    total = 0
    for path in sorted(Path(directory).iterdir()):
        if not _CACHE_ENTRY.fullmatch(path.name):
            continue
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"invalid executable cache entry {path.name}")
        data = path.read_bytes()
        total += len(data)
        if not data or total > limit_bytes:
            raise ValueError("executable cache is empty or exceeds its bounded budget")
        manifest.append([path.name, len(data), hashlib.sha256(data).hexdigest()])
    return manifest


def export_cache(directory: str | os.PathLike, destination: str | os.PathLike) -> str:
    """Copy the compiled entries and their manifest to a new directory; return the manifest SHA-256."""
    source, target = Path(directory), Path(destination)
    entries = cache_manifest(source)
    if not entries:
        raise ValueError("there is no compiled JAX executable to export")
    target.mkdir(parents=True)
    for name, _, _ in entries:
        shutil.copyfile(source / name, target / name)
    encoded = _json_bytes({"generator": GENERATOR, "entries": entries})
    (target / MANIFEST).write_bytes(encoded)
    return hashlib.sha256(encoded).hexdigest()


def install_cache(source: str | os.PathLike, destination: str | os.PathLike, *,
                  expected_manifest_sha256: str | None = None) -> str:
    """Verify an exported cache against its manifest, then copy it; return the manifest SHA-256."""
    source, target = Path(source), Path(destination)
    payload = (source / MANIFEST).read_bytes()
    digest = hashlib.sha256(payload).hexdigest()
    if expected_manifest_sha256 is not None and digest != expected_manifest_sha256:
        raise ValueError("JAX cache manifest differs from its pinned SHA-256")
    entries = cache_manifest(source)
    if not entries or entries != json.loads(payload).get("entries"):
        raise ValueError("JAX cache entries differ from their manifest")
    target.mkdir(parents=True, exist_ok=True)
    for name, _, _ in entries:
        shutil.copyfile(source / name, target / name)
    shutil.copyfile(source / MANIFEST, target / MANIFEST)
    return digest


@dataclass(frozen=True)
class CompiledProgram:
    """An ahead-of-time compiled program and its identity."""

    name: str
    compiled: Any  # jax.stages.Compiled
    identity: dict[str, Any]

    def __call__(self, *args: Any) -> Any:
        return self.compiled(*args)


def aot_compile(name: str, function: Callable[..., Any], abstract_args: Sequence[Any], *,
                in_shardings: Any, out_shardings: Any, donate_argnums: tuple[int, ...] = ()) -> CompiledProgram:
    """Lower and compile ``function`` once for ``abstract_args`` with explicit shardings."""
    import jax

    jitted = jax.jit(function, in_shardings=in_shardings, out_shardings=out_shardings,
                     donate_argnums=donate_argnums)
    compiled = jitted.lower(*abstract_args).compile()
    return CompiledProgram(name, compiled, executable_identity(compiled))


def executable_identity(compiled: Any) -> dict[str, Any]:
    """Digest of the optimized HLO (source paths removed) and the backend executable fingerprint."""
    text = compiled.as_text()
    hlo = None
    if text:
        hlo = hashlib.sha256(re.sub(r'(source_file=")[^"]*/', r"\1", text).encode()).hexdigest()
    executable = compiled.runtime_executable()
    fingerprint = getattr(executable, "fingerprint", None)
    if isinstance(fingerprint, bytes):
        fingerprint = fingerprint.hex()
    return {"optimized_hlo_sha256": hlo, "backend_fingerprint": fingerprint,
            "generated_code_bytes": int(executable.size_of_generated_code_in_bytes())}


def program_identity(programs: Mapping[str, CompiledProgram], extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Host-independent identity of a set of programs plus the runtime that produced them."""
    import jax
    import jaxlib

    device = jax.devices()[0]
    identity = {
        "generator": GENERATOR, "jax": jax.__version__, "jaxlib": jaxlib.__version__,
        "platform": device.platform, "device_kind": device.device_kind,
        "process_count": jax.process_count(), "device_count": jax.device_count(),
        "xla_flags": os.environ.get("XLA_FLAGS", ""),
        "programs": {name: dict(program.identity) for name, program in sorted(programs.items())},
        "extra": json.loads(_json_bytes(dict(extra or {}))),
    }
    identity["sha256"] = identity_digest(identity)
    return identity


def identity_digest(identity: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of an identity, excluding its own ``sha256`` field."""
    return hashlib.sha256(_json_bytes({key: value for key, value in identity.items() if key != "sha256"})).hexdigest()


def verify_agreement(identity: Mapping[str, Any], *, namespace: str,
                     mirror_cache: str | os.PathLike | None = None, timeout_ms: int = _TIMEOUT_MS) -> dict[str, Any]:
    """Require every host's identity to equal host 0's before any update collective runs.

    Uses only the coordinator's key-value store. With ``mirror_cache``, host 0 also publishes
    its bounded cache entries, and the other hosts verify and store them, so every node's scratch
    holds the executables for the next attempt or for ``export_cache``.
    """
    import jax

    rank, hosts = jax.process_index(), jax.process_count()
    local = json.loads(_json_bytes(dict(identity)))
    if hosts == 1:
        identities = [local]
        client = None
    else:
        from jax._src import distributed

        client = distributed.global_state.client
        if client is None:
            raise RuntimeError("the JAX coordinator is unavailable before executable agreement")
        prefix = f"airdream-train/compile/{namespace}"
        client.key_value_set_bytes(f"{prefix}/identity/{rank}", _json_bytes(local))
        identities = [json.loads(client.blocking_key_value_get_bytes(f"{prefix}/identity/{peer}", timeout_ms))
                      for peer in range(hosts)]
    programs = identities[0].get("programs") or {}
    valid = bool(programs) and all(_SHA256.fullmatch(str(item.get("optimized_hlo_sha256")))
                                   for item in programs.values())
    if not valid or any(item != identities[0] for item in identities):
        mismatched = [peer for peer, item in enumerate(identities) if item != identities[0]]
        raise RuntimeError("JAX executable identity mismatch before the first update collective "
                           f"(hosts {mismatched or 'all'} differ from host 0 or lack an HLO digest)")
    mirrored = None
    if mirror_cache is not None and client is not None:
        mirrored = _mirror_cache(client, f"airdream-train/compile/{namespace}", rank, Path(mirror_cache), timeout_ms)
        client.wait_at_barrier(f"airdream-train/compile/{namespace}/mirrored", timeout_ms)
    return {"sha256": identities[0].get("sha256"), "hosts_agreed": hosts, "cache_mirror": mirrored}


def _mirror_cache(client: Any, prefix: str, rank: int, directory: Path, timeout_ms: int) -> dict[str, Any]:
    if rank == 0:
        manifest = cache_manifest(directory)
        client.key_value_set_bytes(f"{prefix}/cache-manifest", _json_bytes(manifest))
    else:
        manifest = json.loads(client.blocking_key_value_get_bytes(f"{prefix}/cache-manifest", timeout_ms))
    if not manifest or sum(size for _, size, _ in manifest) > CACHE_LIMIT_BYTES:
        raise ValueError("missing or oversized executable cache manifest")
    for name, size, digest in manifest:
        if (not _CACHE_ENTRY.fullmatch(name) or not 0 < size <= CACHE_LIMIT_BYTES
                or not _SHA256.fullmatch(digest)):
            raise ValueError("invalid executable cache manifest entry")
        path = directory / name
        if rank == 0:
            with path.open("rb") as stream:
                for offset in range(0, size, _CHUNK):
                    client.key_value_set_bytes(f"{prefix}/cache/{name}/{offset}", stream.read(_CHUNK))
            continue
        temporary = path.with_name(f".{name}.partial")
        try:
            hashed = hashlib.sha256()
            with temporary.open("xb") as stream:
                for offset in range(0, size, _CHUNK):
                    data = client.blocking_key_value_get_bytes(f"{prefix}/cache/{name}/{offset}", timeout_ms)
                    if len(data) != min(_CHUNK, size - offset):
                        raise ValueError(f"executable cache entry {name} has an invalid chunk")
                    stream.write(data)
                    hashed.update(data)
            if hashed.hexdigest() != digest:
                raise ValueError(f"executable cache entry {name} has a wrong digest")
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    encoded = _json_bytes(manifest)
    return {"entries": len(manifest), "bytes": sum(size for _, size, _ in manifest),
            "manifest_sha256": hashlib.sha256(encoded).hexdigest()}


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()
