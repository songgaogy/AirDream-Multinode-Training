# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Sample schemas, ring slot layout, in-order publication, poisoning and the in-process test consumer."""

from __future__ import annotations

import os

import numpy as np
import pytest

from airdream_train.pipeline.ring import COUNT, DeviceEndpoint, DeviceRingFormat, _DevicePublisher, event_fd
from airdream_train.pipeline.schema import Field, SampleSchema
from airdream_train.pipeline.testing import ArrayConsumer

SCHEMA = SampleSchema((
    Field("frames", (2, 3, 4, 3), "uint8"),
    Field("mask", (2,), "bool", False),
    Field("times", (2,), "int64", -1),
    Field("scalar", (), "float32", float("nan")),
))


def test_schema_validates_fields_and_round_trips():
    assert SampleSchema.from_dict(SCHEMA.to_dict()) == SCHEMA
    assert SCHEMA.names == ("frames", "mask", "times", "scalar")
    assert SCHEMA["times"].fill == -1 and SCHEMA.sample_bytes == 72 + 2 + 16 + 4
    arrays = SCHEMA.empty(3)
    SCHEMA.check(arrays, 3)
    assert arrays["times"].tolist() == [[-1, -1]] * 3 and np.isnan(arrays["scalar"]).all()
    for bad in (
        lambda: Field("bad name", (1,), "uint8"),
        lambda: Field("x", (0,), "uint8"),
        lambda: Field("x", (1,), "object"),
        lambda: Field("x", (1,), "uint8", -1),
        lambda: Field("x", (1,), "int32", float("nan")),
        lambda: SampleSchema((Field("x", (1,), "uint8"), Field("x", (2,), "uint8"))),
    ):
        with pytest.raises(ValueError):
            bad()
    with pytest.raises(ValueError, match="expected"):
        SCHEMA.check({**arrays, "times": arrays["times"].astype(np.int32)}, 3)


def test_ring_format_aligns_fields_and_round_trips_through_endpoints():
    ring = DeviceRingFormat(SCHEMA, accumulation=2, units=2, microbatch=4)
    offsets = list(ring.offsets())
    assert [name for name, *_ in offsets] == list(SCHEMA.names)
    assert all(offset % 64 == 0 for *_, offset in offsets)
    assert offsets[0][1] == (2, 4, 2, 3, 4, 3)
    assert ring.slot_bytes % 64 == 0 and ring.metadata_bytes(3) % os.sysconf("SC_PAGE_SIZE") == 0
    assert DeviceRingFormat.from_dict(ring.to_dict()) == ring
    endpoint = DeviceEndpoint(3, 4, 5, 6, ring, 3, 1, True)
    assert DeviceEndpoint.from_dict(endpoint.to_dict()) == endpoint
    with pytest.raises(ValueError):
        DeviceRingFormat(SCHEMA, accumulation=1, units=3, microbatch=2)


def _plan(units: int, count: int) -> np.ndarray:
    plan = np.zeros((1, units, 8), np.uint64)
    plan[:, :, COUNT] = count
    plan[:, :, 5] = 1
    return plan


def test_out_of_order_completion_is_published_in_update_order_and_poisoned_on_release():
    wake, failed = event_fd(), event_fd()
    ring = _DevicePublisher(DeviceRingFormat(SCHEMA, 1, 1, 2), 3, wake, failed, 1, True)
    try:
        slots = [ring.reserve(update, _plan(1, 2), update * 10) for update in (1, 2, 3)]
        assert slots == [0, 1, 2] and ring.reserve(4, _plan(1, 1), 0) is None
        with ring.endpoint.attach() as consumer:
            ring.complete(2)
            ring.complete(3)
            with pytest.raises(TimeoutError):
                consumer.acquire(timeout=0.05)
            ring.complete(1)
            assert ring.ready_count == 3
            loans = [consumer.acquire(timeout=1) for _ in range(3)]
            assert [loan.update for loan in loans] == [1, 2, 3]
            assert [loan.valid_targets for loan in loans] == [10, 20, 30]
            assert loans[0].anchor_counts == (2,)
            with pytest.raises(RuntimeError, match="own loans"):
                consumer.close()
            for loan in loans:
                loan.release()
            with pytest.raises(RuntimeError, match="already released"):
                loans[0].release()
            assert all(np.all(array.view(np.uint8) == 0xA5) for array in ring.mapping.arrays(0).values())
            assert ring.available(4) and os.eventfd_read(wake) == 3
            os.eventfd_write(failed, 1)
            with pytest.raises(RuntimeError, match="stopped"):
                consumer.acquire(timeout=1)
    finally:
        ring.close()
        os.close(wake)
        os.close(failed)


def test_plan_exceeding_the_microbatch_bound_is_rejected():
    wake, failed = event_fd(), event_fd()
    ring = _DevicePublisher(DeviceRingFormat(SCHEMA, 1, 1, 2), 1, wake, failed, 1, False)
    try:
        with pytest.raises(ValueError, match="microbatch bound"):
            ring.reserve(1, _plan(1, 3), 0)
    finally:
        ring.close()
        os.close(wake)
        os.close(failed)


def test_array_consumer_serves_updates_in_order_and_poisons_released_loans():
    def make(update):
        arrays = SCHEMA.empty(1, 2)
        arrays["frames"].fill(update)
        return arrays, 2 * update, (2,)

    consumer = ArrayConsumer(make, start=3)
    first, second = consumer.acquire(), consumer.acquire()
    assert (first.update, second.update, second.valid_targets) == (3, 4, 8)
    assert first.arrays["frames"].shape == (1, 2, 2, 3, 4, 3) and np.all(first.arrays["frames"] == 3)
    first.release()
    assert np.all(first.arrays["frames"] == 0xA5)
    with pytest.raises(RuntimeError):
        first.release()
    consumer.close()
