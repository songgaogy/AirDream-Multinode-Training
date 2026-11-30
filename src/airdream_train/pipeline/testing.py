# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""In-process stand-ins for the shared-memory ring, for backend tests and CPU smoke runs."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping

import numpy as np

__all__ = ["ArrayConsumer", "ArrayLoan"]


class ArrayLoan:
    """Same surface as `pipeline.ring.DeviceLoan`, backed by private numpy arrays."""

    def __init__(self, update: int, arrays: Mapping[str, np.ndarray], valid_targets: int,
                 anchor_counts: tuple[int, ...]) -> None:
        self.update = update
        self.arrays = {name: np.ascontiguousarray(value) for name, value in arrays.items()}
        self.valid_targets = int(valid_targets)
        self.anchor_counts = tuple(int(count) for count in anchor_counts)
        self.input_wait_s = 0.0
        self.released = False

    def release(self) -> None:
        """Mark the loan released and poison its arrays so late reads are visible."""
        if self.released:
            raise RuntimeError("ring loan already released")
        self.released = True
        for value in self.arrays.values():  # poison: a late read of a released slot must be visible
            value.fill(0xA5 if value.dtype == np.uint8 else 0)


class ArrayConsumer:
    """Serve updates from `make(update) -> (arrays, valid_targets, anchor_counts)` in order."""

    def __init__(self, make: Callable[[int], tuple[Mapping[str, np.ndarray], int, tuple[int, ...]]],
                 *, start: int = 0) -> None:
        self._make = make
        self._next = start
        self.regions: tuple[tuple[int, int], ...] = ()
        self.loans: list[ArrayLoan] = []

    def acquire(self, timeout: float | None = None) -> ArrayLoan:
        """Build and return the next update's loan."""
        started = time.perf_counter()
        arrays, valid, counts = self._make(self._next)
        loan = ArrayLoan(self._next, arrays, valid, counts)
        loan.input_wait_s = time.perf_counter() - started
        self._next += 1
        self.loans.append(loan)
        return loan

    def close(self) -> None:
        """Forget issued loans."""
        self.loans.clear()
