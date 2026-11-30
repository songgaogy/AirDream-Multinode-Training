# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Skeleton of a custom pack format (Level 2b): a ``PackFormat`` and its ``PackReader``.

The library stages each pack (a TAR shard) from Ceph to local scratch, verifies it, calls
``prepare`` once, then decodes units into fixed-shape rows of shared-memory ring slots. Your
format only knows how to read one local pack. Rules: the format is picklable and built from
``[data.options]`` keyword arguments, imports neither torch nor JAX, writes only below the
``out_dir`` it is given (after calling ``reserve(n)``), and never touches Ceph.

This skeleton reads fixed-size float32 rows stored back to back in one member of each pack. The
run index (``[data.index] builder``) must describe the pack's segments and samples; see
``airdream_train.datasets.tarsamples.build_tar_index`` for a complete example of an index builder.
"""

from __future__ import annotations

import tarfile
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from airdream_train.core.index import PackRecord
from airdream_train.core.sampler import Unit
from airdream_train.pipeline.format import Reserve
from airdream_train.pipeline.schema import Field, SampleSchema

__all__ = ["MyFormat", "MyReader"]


class MyReader:
    """Decodes units of one prepared pack; one reader per decode worker and pack lease."""

    def __init__(self, pack: PackRecord, rows: np.ndarray) -> None:
        self.pack = pack
        self._rows = rows

    def valid_targets(self, unit: Unit) -> int:
        """Loss-normalization count of a unit, known on the host before decoding."""
        return unit.count

    def decode(self, unit: Unit, out: Mapping[str, np.ndarray]) -> None:
        """Fill ``out[name]`` (shape ``(unit.count, *field.shape)``, pre-filled with the field's fill)."""
        samples = unit.samples()                       # a range of sample numbers inside the segment
        out["x"][:] = self._rows[samples.start:samples[-1] + 1:samples.step]

    def close(self) -> None:
        """Release descriptors and memory maps."""
        self._rows = np.empty((0, 0), np.float32)


class MyFormat:
    """The pack format referenced from ``run.toml`` as ``format = "my_format:MyFormat"``."""

    name = "my-format"

    def __init__(self, width: int = 16, member: str = "rows.f32") -> None:
        self.width = width
        self.member = member

    def schema(self) -> SampleSchema:
        """The fields every sample has; the trainer receives them as device tensors."""
        return SampleSchema((Field("x", (self.width,), "float32", 0),))

    def prepare(self, pack: PackRecord, tar_path: Path, out_dir: Path, reserve: Reserve) -> None:
        """Once per verified pack: extract what ``decode`` needs into ``out_dir`` (charge the ledger first)."""
        with tarfile.open(tar_path) as archive:
            member = archive.getmember(self.member)
            reserve(member.size)
            source = archive.extractfile(member)
            assert source is not None
            (out_dir / "rows.f32").write_bytes(source.read())

    def open(self, pack: PackRecord, tar_path: Path, prepared_dir: Path) -> MyReader:
        """Open a reader over the prepared pack (memory-mapped, read-only)."""
        rows = np.memmap(prepared_dir / "rows.f32", dtype=np.float32, mode="r").reshape(-1, self.width)
        return MyReader(pack, rows)
