# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Canonical JSON encoding and SHA-256 helpers shared by every digest-pinned artifact."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from pathlib import Path
from typing import BinaryIO

__all__ = [
    "BLOCK_BYTES",
    "canonical_json",
    "require_sha256",
    "sha256_bytes",
    "sha256_file",
    "verify_stream",
]

BLOCK_BYTES = 16 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}")


def canonical_json(value: object) -> bytes:
    """Encode JSON with sorted keys, no whitespace and no NaN, so equal values hash equally."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def require_sha256(value: object) -> str:
    """Return ``value`` if it is a lowercase hexadecimal SHA-256 digest, else raise ValueError."""
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def sha256_bytes(data: bytes | bytearray | memoryview) -> str:
    """Return the SHA-256 digest of an in-memory buffer."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, *, block_bytes: int = BLOCK_BYTES) -> str:
    """Return the SHA-256 digest of a file, read sequentially in ``block_bytes`` blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb", buffering=0) as stream:
        while block := stream.read(block_bytes):
            digest.update(block)
    return digest.hexdigest()


def verify_stream(stream: BinaryIO, expected_sha256: str, label: str) -> None:
    """Hash a seekable stream from its start, compare with a pin and rewind it.

    Raises ValueError naming ``label`` on a mismatch.
    """
    require_sha256(expected_sha256)
    stream.seek(0)
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
        digest.update(block)
    if not hmac.compare_digest(digest.hexdigest(), expected_sha256):
        raise ValueError(f"{label} digest mismatch")
    stream.seek(0)
