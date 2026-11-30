# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Continuous CPU decoding of planned frames straight into ring rows.

For each unit and camera the decoder seeks once to the stored keyframe at or
before the first needed frame (MP4 seeks use DTS, so it seeks by keyframe PTS),
then decodes continuously until every needed PTS has appeared, which allows for
B-frame reordering. Frames are selected by PTS equality; a missing PTS is a hard
error naming the pack and member. Frames are converted to RGB at the profile
size and written into their rows; state and actions are copied with ``np.take``.
Decoders are cached per process (least recently used) and keep no descriptor
open between units.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import numpy as np

from ...core.members import Member, MemberView
from .planner import UnitPlan
from .prepare import PreparedPack

__all__ = ["ContinuousDecoder", "DecoderCache"]


class _Decoder:
    def __init__(self, member: Member, tar_fd: int) -> None:
        import av

        self.view = MemberView(tar_fd, member)
        try:
            self.container: Any = av.open(self.view, mode="r")
            try:
                self.stream = self.container.streams.video[0]
                self.stream.codec_context.thread_count = 1
            except BaseException:
                self.container.close()
                raise
        except BaseException:
            self.view.close()
            raise

    def close(self) -> None:
        try:
            self.container.close()
        finally:
            self.view.close()


class DecoderCache:
    """Least-recently-used video decoders keyed by (pack digest, member offset, member size)."""

    def __init__(self, limit: int = 16) -> None:
        if limit < 1:
            raise ValueError("the decoder limit must be positive")
        self._limit = limit
        self._cache: OrderedDict[tuple[str, int, int], _Decoder] = OrderedDict()

    def get(self, member: Member, sha256: str, tar_fd: int) -> _Decoder:
        """Return an attached decoder for a member of the TAR open as ``tar_fd``."""
        key = (sha256, member.offset_data, member.size)
        decoder = self._cache.pop(key, None)
        if decoder is None:
            decoder = _Decoder(member, tar_fd)
        else:
            try:
                decoder.view.attach(tar_fd)
            except BaseException:
                decoder.close()
                raise
        self._cache[key] = decoder
        while len(self._cache) > self._limit:
            _, old = self._cache.popitem(last=False)
            old.close()
        return decoder

    def evict(self, sha256: str) -> None:
        """Close every decoder of one pack."""
        for key in [key for key in self._cache if key[0] == sha256]:
            self._cache.pop(key).close()

    def close(self) -> None:
        while self._cache:
            _, decoder = self._cache.popitem(last=False)
            decoder.close()


class ContinuousDecoder:
    """Write one planned unit into destination rows that arrive pre-filled with the schema fills."""

    def __init__(self, cache: DecoderCache) -> None:
        self.cache = cache

    def decode_unit(self, plan: UnitPlan, pack: PreparedPack, arrays: Mapping[str, np.ndarray],
                    tar_fd: int) -> dict[str, int]:
        """Decode ``plan`` into ``arrays`` (rows ``0..count-1``); return decode counters."""
        count = len(plan.state_rows)
        for key, array in arrays.items():
            if len(array) < count:
                raise ValueError(f"insufficient destination rows: {key}")
        arrays["observation_mask"][:count] = plan.observation_mask
        arrays["observation_ns"][:count] = plan.observation_ns
        stored = pack.arrays
        for key in ("state", "state_mask"):
            np.take(stored[key], plan.state_rows, axis=0, out=arrays[key][:count], mode="clip")
        for key in ("actions", "action_mask"):
            target = arrays[key][:count]
            np.take(stored[key], plan.action_rows, axis=0, out=target, mode="clip")
            target[~plan.action_present] = 0

        seeks = decoded = unique = returned = 0
        frames = arrays["frames"]
        height, width = frames.shape[-3:-1]
        for camera, member_number in enumerate(plan.member_numbers):
            rows, history = np.nonzero(plan.observation_mask[:, camera])
            if not len(rows):
                continue
            member = pack.members[member_number]
            expected = plan.pts[rows, camera, history]
            prior_keyframe = int(plan.keyframe_pts[rows, camera, history].min())
            decoder = self.cache.get(member, pack.sha256, tar_fd)
            try:
                decoder.container.seek(prior_keyframe, stream=decoder.stream, backward=True)
                seeks += 1
                waiting = set(expected.tolist())
                for image in decoder.container.decode(decoder.stream):
                    decoded += 1
                    if image.pts not in waiting:
                        continue
                    rgb = image.reformat(width=width, height=height, format="rgb24")
                    plane = rgb.planes[0]
                    pixels = np.ndarray((height, width, 3), dtype=np.uint8,
                                        buffer=plane, strides=(plane.line_size, 3, 1))
                    matched = expected == image.pts
                    frames[rows[matched], camera, history[matched]] = pixels
                    unique += 1
                    waiting.remove(image.pts)
                    if not waiting:
                        break
                if waiting:
                    raise ValueError(f"pack {member.pack_id} member {member.member_path} is missing "
                                     f"requested PTS {sorted(waiting)}")
                returned += len(expected)
            finally:
                decoder.view.detach()
        return {"seeks": seeks, "decoded_frames": decoded, "unique_frames": unique, "returned_frames": returned}
