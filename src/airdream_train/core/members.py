# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Bounded, seekable views over the payloads of members in verified local TARs."""

from __future__ import annotations

import io
import operator
import os
import stat
import tarfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .digest import verify_stream
from .staging import relative_member_path, scratch_path

__all__ = ["Member", "MemberTable", "MemberView", "pread_member"]


@dataclass(frozen=True, slots=True)
class Member:
    """One regular TAR member: its payload starts at ``offset_data`` and spans ``size`` bytes."""

    pack_id: str
    member_path: str
    offset_data: int
    size: int

    def __post_init__(self) -> None:
        if not isinstance(self.pack_id, str) or not self.pack_id:
            raise ValueError("pack ID must be a nonempty string")
        relative_member_path(self.member_path)
        if type(self.offset_data) is not int or self.offset_data < 512 or self.offset_data % 512:
            raise ValueError("member offsets must be in decoded TAR blocks")
        if type(self.size) is not int or self.size < 0:
            raise ValueError("member size must be a nonnegative integer")


def _scan_tar(path: Path, pack_id: str) -> Iterator[Member]:
    with tarfile.open(path, mode="r:") as archive:
        for info in archive:
            if info.isdir():
                continue
            if not info.isreg():
                raise ValueError(f"pack {pack_id!r} contains a non-regular member: {info.name}")
            yield Member(pack_id, info.name, info.offset_data, info.size)


class MemberTable:
    """Lookup table of regular members by ``(pack_id, member_path)``, in insertion order."""

    def __init__(self, members: Iterable[Member]) -> None:
        self._by_key: dict[tuple[str, str], Member] = {}
        for member in members:
            key = (member.pack_id, member.member_path)
            if key in self._by_key:
                raise ValueError(f"duplicate member {key!r}")
            self._by_key[key] = member

    def __len__(self) -> int:
        return len(self._by_key)

    def __iter__(self) -> Iterator[Member]:
        return iter(self._by_key.values())

    def get(self, pack_id: str, member_path: str) -> Member:
        """Return one member; raise KeyError when it is absent."""
        return self._by_key[pack_id, member_path]

    def paths(self, pack_id: str) -> tuple[str, ...]:
        """Return the member paths of one pack in table order."""
        return tuple(path for owner, path in self._by_key if owner == pack_id)

    @classmethod
    def from_tar(cls, path: str | Path, pack_id: str) -> MemberTable:
        """Read the member headers of a verified local TAR; payloads are skipped, not read."""
        return cls(_scan_tar(scratch_path(path), pack_id))

    @classmethod
    def from_parquet(
        cls, path: str | Path, *, pack_ids: Iterable[str] | None = None, expected_sha256: str | None = None,
    ) -> MemberTable:
        """Load a ``pack_members.parquet`` table (pack_id, member_path, offset_data, size)."""
        from pyarrow import parquet

        selected = None if pack_ids is None else set(pack_ids)
        columns = ("pack_id", "member_path", "offset_data", "size")
        with scratch_path(path).open("rb") as source:
            if expected_sha256 is not None:
                verify_stream(source, expected_sha256, "pack member table")
            with parquet.ParquetFile(source) as file:
                if not set(columns).issubset(file.schema_arrow.names):
                    raise ValueError("pack_members.parquet is missing required columns")

                def records() -> Iterator[Member]:
                    for batch in file.iter_batches(batch_size=32_768, columns=columns):
                        named = batch.to_pydict()
                        for row in zip(*(named[column] for column in columns), strict=True):
                            if selected is None or row[0] in selected:
                                yield Member(*row)

                return cls(records())


def pread_member(fd: int, member: Member, buffer: memoryview | bytearray, position: int = 0) -> None:
    """Fill ``buffer`` exactly from the member payload at ``position``; never read past the member."""
    output = memoryview(buffer).cast("B")
    if position < 0 or position + len(output) > member.size:
        raise ValueError("read outside TAR member")
    offset = member.offset_data + position
    done = 0
    while done < len(output):
        count = os.preadv(fd, [output[done:]], offset + done)
        if count == 0:
            raise OSError("verified TAR was truncated while decoding")
        done += count


class MemberView(io.RawIOBase):
    """A decoder input that can read only one member's payload.

    The caller holds the pack's lease while the view has an attached file
    descriptor. Detach between decoding tasks to keep the cache evictable, and
    reattach to the same verified TAR before using the decoder again.
    """

    def __init__(self, verified_local_path_or_fd: str | Path | int, member: Member) -> None:
        super().__init__()
        self.member = member
        self._fd: int | None = None
        self._position = 0
        self.attach(verified_local_path_or_fd)

    def attach(self, verified_local_path_or_fd: str | Path | int) -> None:
        """Attach a descriptor (duplicated) or path of the verified TAR."""
        if self.closed:
            raise ValueError("member view is closed")
        if self._fd is not None:
            raise ValueError("member view already has an attached TAR")
        if isinstance(verified_local_path_or_fd, int):
            fd = os.dup(verified_local_path_or_fd)
        else:
            path = scratch_path(verified_local_path_or_fd)
            fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("verified TAR must be a regular file")
            if self.member.offset_data + self.member.size > info.st_size:
                raise ValueError("member exceeds verified TAR bounds")
        except BaseException:
            os.close(fd)
            raise
        self._fd = fd

    def detach(self) -> None:
        """Close the attached descriptor; the position is kept."""
        if self._fd is not None:
            fd, self._fd = self._fd, None
            os.close(fd)

    def close(self) -> None:
        self.detach()
        super().close()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        if self.closed:
            raise ValueError("member view is closed")
        return self._position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        position = self.tell()
        offset = operator.index(offset)
        if whence == os.SEEK_CUR:
            offset += position
        elif whence == os.SEEK_END:
            offset += self.member.size
        elif whence != os.SEEK_SET:
            raise ValueError(f"unsupported seek mode: {whence}")
        if not 0 <= offset <= self.member.size:
            raise ValueError("seek outside TAR member")
        self._position = offset
        return offset

    def read(self, size: int = -1) -> bytes:
        remaining = self.member.size - self.tell()
        requested = operator.index(size)
        return super().read(remaining if requested < 0 else min(requested, remaining))

    def readinto(self, buffer: memoryview | bytearray) -> int:
        if self.closed:
            raise ValueError("member view is closed")
        if self._fd is None:
            raise ValueError("member view has no attached TAR")
        output = memoryview(buffer).cast("B")
        count = min(len(output), self.member.size - self._position)
        if count == 0:
            return 0
        nread = os.preadv(self._fd, [output[:count]], self.member.offset_data + self._position)
        if nread == 0:
            raise OSError("verified TAR was truncated while decoding")
        self._position += nread
        return nread
