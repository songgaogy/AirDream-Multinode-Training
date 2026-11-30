# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Reserve whole checkpoint uploads against the Ceph quotas of the authorized destination.

Before an upload starts, the reservation checks the smallest remaining
allowance among: the personal ``/data/<user>`` tree (standard 500 GB limit or
its ``ceph.quota.max_bytes``), every quota-bearing directory between the
destination and that tree, and free space, minus uploads that other nodes have
reserved but not finished. Reservations are small lock-held files, so a
crashed node's reservation disappears with its lock.
"""

from __future__ import annotations

import errno
import fcntl
import os
import re
import shutil
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path

from .checkpoint import CheckpointError
from .staging import CEPH_ROOT

__all__ = ["PERSONAL_CEPH_LIMIT_BYTES", "RESERVATION_DIRECTORY", "ceph_upload_reservation"]

PERSONAL_CEPH_LIMIT_BYTES = 500_000_000_000
RESERVATION_DIRECTORY = ".airdream-checkpoint-reservations"
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*-[0-9]+")


def _remaining(directory: Path, standard_limit: int | None = None) -> float:
    try:
        quota = int(os.getxattr(directory, "ceph.quota.max_bytes"))
    except OSError as error:
        if error.errno not in {errno.ENODATA, errno.ENOTSUP}:
            raise
        quota = 0
    limit = min(quota, standard_limit) if quota and standard_limit else quota or standard_limit
    if limit is None:
        return float("inf")
    return limit - int(os.getxattr(directory, "ceph.dir.rbytes"))


def ceph_upload_reservation(
    project: str | Path, attempt_id: str, slot: int,
) -> Callable[[int], AbstractContextManager[None]]:
    """Return ``reserve(size)``: a context that holds a reservation for one complete object.

    ``project`` is the authorized destination below ``/data/<user>``; the
    attempt ID and node slot name the reservation.
    """
    destination = Path(project).resolve()
    if not destination.is_relative_to(CEPH_ROOT) or destination == CEPH_ROOT:
        raise ValueError("a Ceph quota reservation requires an authorized project path")
    if (not isinstance(attempt_id, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._]*", attempt_id) is None
            or type(slot) is not int or slot < 0):
        raise ValueError("a Ceph checkpoint reservation requires an attempt identifier and node slot")
    personal = CEPH_ROOT / destination.relative_to(CEPH_ROOT).parts[0]
    reservations = personal / RESERVATION_DIRECTORY
    name = f"{attempt_id}-{slot}"

    @contextmanager
    def reserve(size: int) -> Iterator[None]:
        reservations.mkdir(mode=0o700, exist_ok=True)
        path = reservations / name
        with (reservations / ".lock").open("a+b") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            outstanding = 0
            for item in reservations.iterdir():
                if _NAME.fullmatch(item.name):
                    with item.open("r+") as candidate:
                        try:
                            fcntl.flock(candidate.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            outstanding += int(candidate.read())
                        else:
                            item.unlink()
            limits = [_remaining(personal, PERSONAL_CEPH_LIMIT_BYTES), shutil.disk_usage(destination).free]
            for directory in (destination, *destination.parents):
                if directory == personal:
                    break
                limits.append(_remaining(directory))
            if size + outstanding > min(limits):
                raise CheckpointError("insufficient Ceph quota for the complete checkpoint object")
            with path.open("x") as reservation:
                fcntl.flock(reservation.fileno(), fcntl.LOCK_EX)
                reservation.write(str(size))
                reservation.flush()
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
                try:
                    yield
                finally:
                    fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
                    path.unlink(missing_ok=True)

    return reserve
