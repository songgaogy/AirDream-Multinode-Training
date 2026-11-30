# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Per-device transfer: bitwise equal to a host join, and independent of released slots."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")

from jax_support import ACCUMULATION, MICROBATCH, consumers, schema

from airdream_train.jax.dist import batch_sharding, count_sharding, single_process_topology
from airdream_train.jax.feed import JaxDeviceFeed, default_domains

pytestmark = pytest.mark.skipif(jax.device_count() < 8, reason="needs eight host-platform devices")


def _layout() -> dict:
    return {field.name: ((ACCUMULATION, MICROBATCH, *field.shape), np.dtype(field.dtype))
            for field in schema().fields}


def _feed(nodes: int) -> tuple:
    topology = single_process_topology(nodes=nodes)
    feed = JaxDeviceFeed(batch_sharding(topology.mesh), topology.local_devices, layout=_layout())
    return topology, feed


@pytest.mark.parametrize("nodes", [1, 2])
def test_assembly_equals_host_join_bitwise(nodes: int) -> None:
    topology, feed = _feed(nodes)
    try:
        lanes = consumers(len(topology.local_devices), start=5)
        loans = [consumer.acquire() for consumer in lanes]
        joined = {name: np.concatenate([loan.arrays[name] for loan in loans], axis=1) for name in _layout()}
        valid = np.asarray([loan.valid_targets for loan in loans], dtype=np.int32)
        transfer = feed.submit(loans)
        batch, counts = transfer.arrays()
        transfer.wait_released()
        assert all(loan.released for loan in loans)
        assert transfer.update == 5 and transfer.valid_targets == int(valid.sum())
        for name, host in joined.items():
            reference = jax.device_put(host, batch_sharding(topology.mesh))
            assert batch[name].sharding == reference.sharding and batch[name].dtype == host.dtype
            assert np.asarray(batch[name]).tobytes() == host.tobytes()
            for ours, theirs in zip(batch[name].addressable_shards, reference.addressable_shards, strict=True):
                assert ours.device == theirs.device and ours.index == theirs.index
                assert np.asarray(ours.data).tobytes() == np.asarray(theirs.data).tobytes()
        assert counts.sharding == count_sharding(topology.mesh)
        assert np.array_equal(np.asarray(counts), valid)
    finally:
        feed.close()


def test_released_and_overwritten_slots_leave_device_arrays_unchanged() -> None:
    _, feed = _feed(1)
    try:
        loans = [consumer.acquire() for consumer in consumers(8)]
        kept = [{name: value.copy() for name, value in loan.arrays.items()} for loan in loans]
        transfer = feed.submit(loans)
        batch, _ = transfer.arrays()
        transfer.wait_released()
        for loan in loans:  # ArrayLoan.release poisoned every slot; now overwrite it as a producer would
            assert loan.released and int(loan.arrays["image"].flat[0]) == 0xA5
            for value in loan.arrays.values():
                value[...] = 1
        for name in _layout():
            expected = np.concatenate([lane[name] for lane in kept], axis=1)
            assert np.asarray(batch[name]).tobytes() == expected.tobytes()
    finally:
        feed.close()


def test_invalid_loan_is_released_and_reported() -> None:
    _, feed = _feed(1)
    try:
        loans = [consumer.acquire() for consumer in consumers(8)]
        loans[3].arrays["x"] = loans[3].arrays["x"][:, :1]
        transfer = feed.submit(loans)
        with pytest.raises(ValueError, match="loan field 'x'"):
            transfer.arrays()
        with pytest.raises(ValueError):
            transfer.wait_released()
        assert all(loan.released for loan in loans)
    finally:
        with pytest.raises(ValueError):
            feed.close()


def test_default_domains_pair_lanes() -> None:
    assert default_domains(8) == ((0, 1), (2, 3), (4, 5), (6, 7))
    assert default_domains(3) == ((0, 1), (2,))
