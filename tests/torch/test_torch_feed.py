# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Device feed and host-count reduction (CPU, one gloo rank)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import _torch_helpers as helpers

from airdream_train.pipeline.testing import ArrayConsumer
from airdream_train.torch.feed import TorchDeviceFeed, TorchUpdateCounts, UpdateCounts


@pytest.fixture(scope="module")
def ctx():
    with helpers.world() as context:
        yield context


class _Loan:
    def __init__(self, arrays: dict[str, np.ndarray]) -> None:
        self.update, self.arrays, self.valid_targets = 0, arrays, 1
        self.anchor_counts, self.input_wait_s, self.released = (2,), 0.0, False

    def release(self) -> None:
        self.released = True


def test_copy_completes_before_the_loan_is_released():
    consumer = ArrayConsumer(helpers.make_data(0, 3, 4))
    loan = consumer.acquire()
    snapshot = {name: value.copy() for name, value in loan.arrays.items()}
    feed = TorchDeviceFeed("cpu")
    ready = feed.submit(loan)
    assert loan.released
    assert not np.array_equal(loan.arrays["x"], snapshot["x"])  # ArrayLoan poisons released memory
    assert len(ready.microbatches) == 3 and ready.valid_targets == loan.valid_targets
    for index, batch in enumerate(ready.microbatches):
        ready.wait_microbatch(index)
        for name, tensor in batch.items():
            np.testing.assert_array_equal(tensor.numpy(), snapshot[name][index], strict=True)
    feed.close()


def test_selected_fields_only():
    feed = TorchDeviceFeed("cpu", fields=("x", "mask"))
    ready = feed.submit(ArrayConsumer(helpers.make_data(0, 2, 3)).acquire())
    assert all(set(batch) == {"x", "mask"} for batch in ready.microbatches)
    feed.close()


@pytest.mark.parametrize(
    "arrays",
    [
        {"x": np.zeros((2, 3, 8), np.float32)[:, :, ::2]},  # not C-contiguous
        {"x": np.zeros((2, 3), np.float32), "y": np.zeros((1, 3), np.float32)},  # accumulation differs
        {},
    ],
)
def test_invalid_loan_is_released_and_rejected(arrays):
    loan = _Loan(arrays)
    with pytest.raises(ValueError):
        TorchDeviceFeed("cpu").submit(loan)
    assert loan.released


def test_cuda_needs_registered_regions():
    with pytest.raises(ValueError, match="regions"):
        TorchDeviceFeed("cuda", ())


def test_counts_reduce_in_update_order(ctx):
    counts = TorchUpdateCounts(start_update=5)
    counts.submit(5, 3)
    counts.submit(6, 0, stop=True)
    assert counts.pending == 2 and counts.next_update == 7
    with pytest.raises(ValueError):
        counts.submit(8, 1)
    with pytest.raises(ValueError):
        counts.submit(7, -1)
    with pytest.raises(ValueError):
        counts.take(6)
    assert counts.take(5) == UpdateCounts(5, 3, 3, False)
    assert counts.take(6) == UpdateCounts(6, 0, 0, True)
    counts.submit(7, 1)
    with pytest.raises(RuntimeError):
        counts.reset(0)  # a reduction is still in flight
    counts.drain()
    counts.reset(0)
    counts.close()
