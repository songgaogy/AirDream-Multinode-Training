# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""The dataset adapter API: a :class:`PackFormat` decodes the samples of one pack into fixed-shape rows.

Lifecycle inside :class:`~airdream_train.pipeline.producer.NodeProducer`:

1. ``prepare(pack, tar_path, out_dir, reserve)`` runs once per verified pack,
   in first-use order, on the preparation threads of the producer process.
   ``out_dir`` exists and is empty; the format may write memory-mappable
   arrays there. Before writing ``n`` bytes it must call ``reserve(n)``, which
   charges the scratch ledger (and may raise ``DataBudgetExceeded``).
2. ``open(pack, tar_path, prepared_dir)`` returns a :class:`PackReader`. The
   planner opens one to count valid targets on the host; every decode worker
   process opens and caches its own while the pack is leased, and closes it
   before the lease ends.
3. ``reader.decode(unit, out)`` writes the unit's samples. Every
   ``out[name]`` is a C-contiguous view of shape ``(unit.count, *field.shape)``
   in the final ring slot, pre-filled with the field's fill value; masked cells
   keep that fill. It may return a mapping of numeric counters that the
   producer sums into its telemetry.

Formats are picklable (they are sent to spawned decode workers), are built from
``(name, options)`` by :func:`airdream_train.datasets.get_format`, and import
neither torch nor JAX.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from ..core.index import PackRecord
from ..core.sampler import Unit
from .schema import SampleSchema

__all__ = ["DecodeStats", "PackFormat", "PackReader", "Reserve"]

Reserve = Callable[[int], None]
DecodeStats = Mapping[str, int | float]


@runtime_checkable
class PackReader(Protocol):
    """Decoder for one opened pack."""

    def valid_targets(self, unit: Unit) -> int:
        """Loss-normalization count of a unit, known on the host before decoding (usually ``unit.count``)."""
        ...

    def decode(self, unit: Unit, out: Mapping[str, np.ndarray]) -> DecodeStats | None:
        """Write every row of ``out``; masked cells keep the pre-filled fill value."""
        ...

    def close(self) -> None:
        """Release file descriptors and memory maps of the pack."""
        ...


@runtime_checkable
class PackFormat(Protocol):
    """A picklable dataset adapter."""

    name: str

    def schema(self) -> SampleSchema:
        """The per-sample fields this format writes."""
        ...

    def prepare(self, pack: PackRecord, tar_path: Path, out_dir: Path, reserve: Reserve) -> None:
        """Index a verified local pack once; call ``reserve(n)`` before writing ``n`` bytes to ``out_dir``."""
        ...

    def open(self, pack: PackRecord, tar_path: Path, prepared_dir: Path) -> PackReader:
        """Open a reader over a prepared pack."""
        ...
