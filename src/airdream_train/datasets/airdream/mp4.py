# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Read H.264 presentation timestamps and sync samples from MP4 ``moov`` sample tables.

Preparation reads only box headers and the ``moov`` payload, never media data.
Files outside the supported subset raise :class:`UnsupportedMP4`; preparation
then falls back to one packet demux of that file (:func:`demux_timeline`).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ...core.members import MemberView

__all__ = ["MP4Timeline", "UnsupportedMP4", "demux_timeline", "read_moov"]


class UnsupportedMP4(ValueError):
    """The MP4 needs libavformat's packet index to preserve reference semantics."""


@dataclass(frozen=True, slots=True)
class MP4Timeline:
    """Sorted presentation timestamps, sorted sync-sample timestamps and the track time base."""

    pts: np.ndarray
    keys: np.ndarray
    time_base: Fraction
    moov_bytes_read: int
    fallback: str | None = None


def _header(read, pos: int, end: int) -> tuple[str, int, int]:
    """Return (type, payload start, box end) of the box at pos."""
    if end - pos < 8:
        raise ValueError("truncated box header")
    size, kind = struct.unpack(">I4s", read(pos, 8))
    header = 8
    if size == 1:
        if end - pos < 16:
            raise ValueError("truncated 64-bit box header")
        size = struct.unpack(">Q", read(pos + 8, 8))[0]
        header = 16
    elif size == 0:
        size = end - pos
    if size < header or pos + size > end:
        raise ValueError(f"invalid size for box {kind!r}")
    return kind.decode("latin-1"), pos + header, pos + size


def _children(buf: memoryview, start: int, end: int):
    def read(offset: int, length: int) -> bytes:
        return bytes(buf[offset:offset + length])

    pos = start
    while pos < end:
        kind, payload, stop = _header(read, pos, end)
        yield kind, payload, stop
        pos = stop


def _array(buf: memoryview, offset: int, end: int, dtype, count: int) -> np.ndarray:
    dtype = np.dtype(dtype)
    if count < 0 or offset + count * dtype.itemsize > end:
        raise ValueError("sample table overruns its box")
    return np.frombuffer(buf, dtype=dtype, count=count, offset=offset)


def _u32(buf: memoryview, offset: int) -> int:
    return struct.unpack_from(">I", buf, offset)[0]


def _timescale(buf: memoryview, start: int) -> int:
    version = buf[start]
    if version not in (0, 1):
        raise UnsupportedMP4(f"unsupported timescale box version {version}")
    return _u32(buf, start + (20 if version == 1 else 12))


def _trak(buf: memoryview, start: int, end: int) -> dict:
    track = {"boxes": set()}

    def walk(a: int, b: int, path: str) -> None:
        for kind, payload, stop in _children(buf, a, b):
            name = f"{path}/{kind}"
            track["boxes"].add(name)
            if kind in ("mdia", "minf", "stbl", "edts"):
                walk(payload, stop, name)
            elif kind == "mdhd":
                track["timescale"] = _timescale(buf, payload)
            elif kind == "hdlr":
                track["handler"] = bytes(buf[payload + 8:payload + 12]).decode("latin-1")
            elif kind == "stsd":
                if _u32(buf, payload + 4) != 1:
                    raise UnsupportedMP4("expected one sample description")
                track["codec"] = bytes(buf[payload + 12:payload + 16]).decode("latin-1")
            elif kind in ("stts", "ctts", "stss", "stps", "elst"):
                version, count = buf[payload], _u32(buf, payload + 4)
                first = payload + 8
                if kind == "stts":
                    track[kind] = _array(buf, first, stop, [("n", ">u4"), ("d", ">u4")], count)
                elif kind == "ctts":
                    # libavformat reads the offset as signed for either version.
                    track[kind] = _array(buf, first, stop, [("n", ">u4"), ("d", ">i4")], count)
                elif kind in ("stss", "stps"):
                    track[kind] = _array(buf, first, stop, ">u4", count)
                else:
                    if version not in (0, 1):
                        raise UnsupportedMP4(f"unsupported edit list version {version}")
                    layout = (
                        [("d", ">u8"), ("t", ">i8"), ("ri", ">i2"), ("rf", ">i2")] if version == 1
                        else [("d", ">u4"), ("t", ">i4"), ("ri", ">i2"), ("rf", ">i2")]
                    )
                    track[kind] = _array(buf, first, stop, layout, count)
            elif kind == "stsz":
                fixed, count = _u32(buf, payload + 4), _u32(buf, payload + 8)
                track["sample_count"] = count
                if fixed == 0:
                    _array(buf, payload + 12, stop, ">u4", count)
            elif kind == "stz2":
                bits, count = buf[payload + 7], _u32(buf, payload + 8)
                if bits not in (4, 8, 16):
                    raise UnsupportedMP4(f"invalid compact sample size width {bits}")
                track["sample_count"] = count
                _array(buf, payload + 12, stop, "u1", (count * bits + 7) // 8)

    walk(start, end, "trak")
    return track


def _rescale(value: int, numerator: int, denominator: int) -> int:
    """av_rescale with AV_ROUND_NEAR_INF for nonnegative values."""
    return (value * numerator + denominator // 2) // denominator


def _derive(track: dict, movie_timescale: int, member_size: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Per-sample presentation timestamps with libavformat's default edit-list handling.

    Supported: no edit list, or exactly one edit with media_time >= 0, rate
    1, no empty edits; nonnegative ctts; positive stts deltas. Everything
    else uses the prep-time packet-index fallback.
    """
    count = track.get("sample_count")
    timescale = track.get("timescale")
    if not count or count > member_size or timescale is None or timescale < 100 or "stts" not in track:
        raise UnsupportedMP4("video track lacks stsz, mdhd timescale or stts")
    stts = track["stts"]
    if int(stts["n"].sum()) != count:
        raise UnsupportedMP4("stts sample total differs from stsz")
    deltas = np.repeat(stts["d"].astype(np.int64), stts["n"].astype(np.int64))
    if np.any(deltas <= 0):
        raise UnsupportedMP4("zero or negative stts delta")
    dts = np.zeros(count, np.int64)
    np.cumsum(deltas[:-1], out=dts[1:])
    has_ctts = "ctts" in track
    if has_ctts:
        ctts = track["ctts"]
        if int(ctts["n"].sum()) != count:
            raise UnsupportedMP4("ctts sample total differs from stsz")
        offsets = np.repeat(ctts["d"].astype(np.int64), ctts["n"].astype(np.int64))
        if np.any(offsets < 0):
            raise UnsupportedMP4("negative composition offsets require libavformat timestamp handling")
        cts = dts + offsets
    else:
        cts = dts.copy()
    if track.get("codec") not in ("avc1", "avc3"):
        raise UnsupportedMP4("video sample entry is not H.264")
    if "stps" in track:
        raise UnsupportedMP4("partial sync samples (stps)")
    if any(name.endswith(("/sgpd", "/sbgp")) for name in track["boxes"]):
        raise UnsupportedMP4("sample groups (sgpd/sbgp) may alter libavformat keyframe flags")
    if "stss" in track:
        numbers = track["stss"].astype(np.int64)
        if np.any(numbers < 1) or np.any(numbers > count):
            raise UnsupportedMP4("stss sample number outside the track")
        key = np.zeros(count, bool)
        key[numbers - 1] = True
    else:
        key = np.ones(count, bool)

    if "elst" not in track or len(track["elst"]) == 0:
        pts = cts
    else:
        elst = track["elst"]
        if len(elst) != 1:
            raise UnsupportedMP4(f"edit list with {len(elst)} entries")
        media_time, rate = int(elst["t"][0]), (int(elst["ri"][0]), int(elst["rf"][0]))
        if media_time < 0:
            raise UnsupportedMP4("empty edit")
        if rate != (1, 0):
            raise UnsupportedMP4("edit media rate other than 1")
        if movie_timescale <= 0 or int(elst["d"][0]) <= 0:
            raise UnsupportedMP4("zero movie timescale or edit duration")
        duration = _rescale(int(elst["d"][0]), timescale, movie_timescale)
        stop = media_time + duration
        # find_prev_closest_index: last keyframe with DTS <= media time, then
        # back to a keyframe whose PTS is <= media time.
        candidates = np.flatnonzero(key & (dts <= media_time))
        if not len(candidates):
            raise UnsupportedMP4("no keyframe at or before the edit media time")
        first = int(candidates[-1])
        while first >= 0 and not (key[first] and cts[first] <= media_time):
            first -= 1
        if first < 0:
            raise UnsupportedMP4("no keyframe PTS at or before the edit media time")
        last, found_after = count - 1, False
        for k in range(first, count):
            frame_duration = int(dts[k + 1] - dts[k]) if k + 1 < count else duration
            if cts[k] + frame_duration >= stop and key[k]:
                if has_ctts and not found_after:
                    found_after = True
                    continue
                last = k
                break
        kept = np.arange(first, last + 1)
        inside = (cts[kept] >= media_time) & (cts[kept] < stop)
        if not inside.any():
            raise UnsupportedMP4("edit selects no sample")
        start = int(kept[np.flatnonzero(inside)[0]])
        corrected = int(cts[kept][inside].min()) - int(dts[start])
        pts = cts[kept] - dts[start] - max(corrected, 0)
        key = key[kept]
    return np.sort(pts), np.unique(pts[key]), int(timescale)


def read_moov(view: MemberView) -> MP4Timeline:
    """Read top-level box headers and the moov payload, skipping mdat."""

    bytes_read = 0

    def read(offset: int, size: int) -> bytes:
        nonlocal bytes_read
        view.seek(offset)
        contents = view.read(size)
        if len(contents) != size:
            raise ValueError("truncated MP4 metadata")
        bytes_read += size
        return contents

    moov = None
    position = 0
    while position < view.member.size:
        kind, payload, stop = _header(read, position, view.member.size)
        if kind in ("moof", "mfra"):
            raise UnsupportedMP4("fragmented MP4")
        if kind == "moov":
            if moov is not None:
                raise UnsupportedMP4("multiple moov boxes")
            moov = (payload, stop)
        position = stop
    if moov is None:
        raise UnsupportedMP4("missing moov")
    payload, stop = moov
    buf = memoryview(read(payload, stop - payload))
    movie_timescale = 0
    videos = []
    for kind, offset, end in _children(buf, 0, len(buf)):
        if kind == "mvex":
            raise UnsupportedMP4("fragmented MP4")
        if kind == "mvhd":
            movie_timescale = _timescale(buf, offset)
        if kind == "trak":
            track = _trak(buf, offset, end)
            if track.get("handler") == "vide":
                videos.append(track)
    if len(videos) != 1:
        raise UnsupportedMP4("expected one video track")
    pts, keys, timescale = _derive(videos[0], movie_timescale, view.member.size)
    if not len(keys):
        raise UnsupportedMP4("no sync samples")
    return MP4Timeline(pts, keys, Fraction(1, timescale), bytes_read)


def demux_timeline(view: MemberView, fallback: str) -> MP4Timeline:
    """Build the prep-time fallback once for an unsupported file."""
    import av

    view.seek(0)
    with av.open(view, mode="r") as container:
        if len(container.streams.video) != 1:
            raise ValueError(f"expected one video stream in {view.member.member_path}")
        stream = container.streams.video[0]
        if stream.codec_context.name != "h264" or not 0 < float(stream.time_base) <= 0.01:
            raise ValueError(f"invalid H.264 stream or time base: {view.member.member_path}")
        pts, keys = [], []
        for packet in container.demux(stream):
            if packet.pts is not None:
                pts.append(packet.pts)
                if packet.is_keyframe:
                    keys.append(packet.pts)
        return MP4Timeline(
            np.sort(np.asarray(pts, dtype=np.int64)), np.unique(np.asarray(keys, dtype=np.int64)),
            stream.time_base, 0, fallback,
        )
