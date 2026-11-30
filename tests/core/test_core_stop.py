# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""A shared stop boundary agreed by supervisors progressing at different speeds."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import Event

import pytest

from airdream_train.core.stop import StopServer, StopState, agree_stop


def test_tcp_agreement_stops_both_nodes(tmp_path):
    with ExitStack() as stack:
        paths = [tmp_path / f"node-{index}.stop" for index in range(2)]
        nodes = [stack.enter_context(StopState(path, create=True)) for path in paths]
        ranks = [stack.enter_context(StopState(path)) for path in paths]
        endpoints = [stack.enter_context(StopServer(("127.0.0.1", 0), node, "fixture")) for node in nodes]
        addresses = [endpoint.address for endpoint in endpoints]
        assert ranks[0].claim(8)  # includes prefetched host reductions
        assert ranks[1].claim(5)
        assert [rank.stop_update for rank in ranks] == [None, None]
        with pytest.raises(RuntimeError, match="invalid supervisor stop request"):
            agree_stop(addresses, "wrong token")
        assert agree_stop(addresses, "fixture") == 9
        assert all(rank.claim(8) for rank in ranks)
        assert [rank.stop_update for rank in ranks] == [9, 9]
        assert not any(rank.claim(9) for rank in ranks)
        assert agree_stop(addresses, "fixture") == 9


def test_prepare_excludes_racing_claims(tmp_path):
    path = tmp_path / "node.stop"
    with StopState(path, create=True) as supervisor, StopState(path) as rank, ThreadPoolExecutor(1) as pool:
        assert rank.claim(2)
        assert supervisor._prepare() == (2, -1)
        attempting = Event()

        def claim():
            attempting.set()
            return rank.claim(3)

        dispatched = pool.submit(claim)
        assert attempting.wait(1)
        assert not dispatched.done()
        supervisor._commit(3)
        assert not dispatched.result(1)
