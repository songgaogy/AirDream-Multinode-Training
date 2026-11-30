# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Fixed-shape sample schemas: the per-sample fields every ring slot and loan carries."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from math import prod

import numpy as np

__all__ = ["Field", "SampleSchema"]

_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True)
class Field:
    """One per-sample array: ``shape`` excludes batch dimensions; masked and padding rows hold ``fill``.

    ``dtype`` is a numpy dtype name in native byte order; images stay ``"uint8"``.
    """

    name: str
    shape: tuple[int, ...]
    dtype: str
    fill: int | float | bool = 0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or _NAME.fullmatch(self.name) is None:
            raise ValueError(f"invalid field name: {self.name!r}")
        shape = tuple(self.shape)
        if any(type(size) is not int or size < 1 for size in shape):
            raise ValueError(f"field {self.name} needs positive integer dimensions")
        object.__setattr__(self, "shape", shape)
        try:
            dtype = np.dtype(self.dtype)
        except TypeError as error:
            raise ValueError(f"field {self.name} has an invalid dtype {self.dtype!r}") from error
        if dtype.hasobject or dtype.fields is not None or dtype.subdtype is not None or not dtype.isnative:
            raise ValueError(f"field {self.name} needs a native scalar dtype")
        object.__setattr__(self, "dtype", dtype.name)
        if isinstance(self.fill, (bool, np.bool_)):
            fill: int | float | bool = bool(self.fill)
        elif isinstance(self.fill, (int, np.integer)):
            fill = int(self.fill)
        elif isinstance(self.fill, (float, np.floating)):
            fill = float(self.fill)
        else:
            raise TypeError(f"field {self.name} fill must be a number or boolean")
        nan = isinstance(fill, float) and math.isnan(fill)
        if nan and dtype.kind not in "fc" or not nan and np.array(fill).astype(dtype).item() != fill:
            raise ValueError(f"field {self.name} fill {fill!r} is not representable as {dtype.name}")
        object.__setattr__(self, "fill", fill)

    @property
    def np_dtype(self) -> np.dtype:
        """The numpy dtype."""
        return np.dtype(self.dtype)

    @property
    def sample_bytes(self) -> int:
        """Bytes per sample."""
        return prod(self.shape) * self.np_dtype.itemsize

    def to_dict(self) -> dict:
        return {"name": self.name, "shape": list(self.shape), "dtype": self.dtype, "fill": self.fill}


@dataclass(frozen=True)
class SampleSchema:
    """An ordered tuple of uniquely named fields."""

    fields: tuple[Field, ...]

    def __post_init__(self) -> None:
        fields = tuple(self.fields)
        if not fields or any(not isinstance(item, Field) for item in fields):
            raise ValueError("a sample schema needs one or more Field entries")
        names = [item.name for item in fields]
        if len(set(names)) != len(names):
            raise ValueError("sample schema field names must be unique")
        object.__setattr__(self, "fields", fields)

    def __iter__(self) -> Iterator[Field]:
        return iter(self.fields)

    def __len__(self) -> int:
        return len(self.fields)

    def __getitem__(self, name: str) -> Field:
        for item in self.fields:
            if item.name == name:
                return item
        raise KeyError(name)

    @property
    def names(self) -> tuple[str, ...]:
        """Field names in order."""
        return tuple(item.name for item in self.fields)

    @property
    def sample_bytes(self) -> int:
        """Bytes of one sample across all fields."""
        return sum(item.sample_bytes for item in self.fields)

    def empty(self, *leading: int) -> dict[str, np.ndarray]:
        """Allocate C-contiguous arrays of shape ``(*leading, *field.shape)`` filled with each fill."""
        return {item.name: np.full((*leading, *item.shape), item.fill, dtype=item.np_dtype) for item in self.fields}

    def check(self, arrays: Mapping[str, np.ndarray], *leading: int) -> None:
        """Raise ValueError unless ``arrays`` has exactly these fields with the given leading shape."""
        if set(arrays) != set(self.names):
            raise ValueError(f"arrays have fields {sorted(arrays)}, expected {sorted(self.names)}")
        for item in self.fields:
            array = arrays[item.name]
            if array.dtype != item.np_dtype or array.shape != (*leading, *item.shape):
                raise ValueError(f"field {item.name} is {array.dtype}{array.shape}, "
                                 f"expected {item.dtype}{(*leading, *item.shape)}")

    def to_dict(self) -> dict:
        """JSON-compatible description."""
        return {"fields": [item.to_dict() for item in self.fields]}

    @classmethod
    def from_dict(cls, data: Mapping | Sequence) -> SampleSchema:
        """Rebuild from :meth:`to_dict` output (or a bare list of field mappings)."""
        rows = data["fields"] if isinstance(data, Mapping) else data
        return cls(tuple(Field(row["name"], tuple(row["shape"]), row["dtype"], row.get("fill", 0)) for row in rows))
