# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Address the frames and rows of a unit by vectorized integer arithmetic over a prepared pack.

On the nominal grid, the frame of episode-local index ``i`` is ``frame_offset + i``
in the camera file and its PTS is ``(frame_offset + i) x pts_step``. History
frames use the exact rule ``frame x 10^9 // fps`` against the anchor time plus
the profile offset; frames before the episode start are masked. Camera spans off
the grid use their stored timeline with the same "latest at or before" rule
and the profile's maximum age and camera skew. State is the anchor row, actions
the next ``action_horizon`` rows inside the episode.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ...core.sampler import Unit
from .prepare import PreparedPack
from .profile import NS, RobotProfile

__all__ = ["PreparedPlanner", "UnitPlan"]


@dataclass(frozen=True, slots=True)
class UnitPlan:
    """Per-unit row, frame and mask arrays in the profile's camera and history order."""

    unit: Unit
    state_rows: np.ndarray
    action_rows: np.ndarray
    action_present: np.ndarray
    member_numbers: tuple[int, ...]
    pts: np.ndarray
    keyframe_pts: np.ndarray
    observation_ns: np.ndarray
    observation_mask: np.ndarray
    valid_targets: int


class PreparedPlanner:
    """Plan units of prepared packs for one :class:`RobotProfile`."""

    def __init__(self, profile: RobotProfile) -> None:
        self.profile = profile
        self._offsets = np.asarray(profile.history_offsets_ns, dtype=np.int64)
        self._horizon = np.arange(1, profile.action_horizon + 1, dtype=np.int64)

    def _target_count(self, pack: PreparedPack, start: int, length: int, offsets: np.ndarray) -> int:
        counts = pack.arrays["action_counts"]
        first = start + offsets + 1
        end = start + np.minimum(offsets + self.profile.action_horizon + 1, length)
        return int(np.sum(counts[end] - counts[first]))

    def valid_targets(self, unit: Unit, pack: PreparedPack) -> int:
        """Number of valid action cells of the unit (its loss-normalization count)."""
        _, episode, offsets = pack.episode_offsets(unit)
        return self._target_count(pack, int(episode["row_start"]), int(episode["length"]), offsets)

    def plan_unit(self, unit: Unit, pack: PreparedPack) -> UnitPlan:
        """Resolve every frame, row and mask of one unit."""
        row, episode, offsets = pack.episode_offsets(unit)
        start, length, fps = (int(episode[key]) for key in ("row_start", "length", "fps"))
        arrays = pack.arrays
        if fps:
            first_ns = 0
            ticks = offsets * NS // fps
        else:
            first_ns = int(arrays["anchor_times"][start])
            ticks = arrays["anchor_times"][start + offsets]
        requested = ticks[:, None] + self._offsets
        previous = grid_ns = on_grid = None
        if fps:
            previous = ((requested + 1) * fps - 1) // NS
            on_grid = (previous >= 0) & (previous < length)
            grid_ns = previous * NS // fps
            if self.profile.max_age_ns < (NS + fps - 1) // fps:
                on_grid &= requested - grid_ns <= self.profile.max_age_ns

        shape = (len(offsets), len(self.profile.camera_roles), len(self._offsets))
        pts, keys = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
        observation = np.full(shape, -1, np.int64)
        valid = np.zeros(shape, bool)
        members = []
        fallback_timeline = False
        for camera_index, role in enumerate(self.profile.camera_roles):
            index = pack.role_indices.get(role)
            camera = arrays["cameras"][row, index] if index is not None else None
            if camera is None or camera["member"] < 0:
                members.append(-1)
                continue
            members.append(int(camera["member"]))
            if camera["is_arithmetic"]:
                assert previous is not None and grid_ns is not None and on_grid is not None
                values = (camera["frame_offset"] + previous) * camera["pts_step"]
                times, present = grid_ns, on_grid
            else:
                fallback_timeline = True
                at = int(camera["timeline_start"])
                stop = at + int(camera["timeline_count"])
                timeline = arrays["camera_times"][at:stop]
                selected = np.searchsorted(timeline, requested, side="right") - 1
                present = (selected >= 0) & (requested >= first_ns)
                selected = np.maximum(selected, 0)
                values = arrays["camera_pts"][at + selected]
                times = timeline[selected]
                present &= (times >= first_ns) & (requested - times <= self.profile.max_age_ns)
            at = int(camera["keys_start"])
            sync_pts = arrays["keyframes"][at:at + int(camera["keys_count"])]
            key_index = np.maximum(np.searchsorted(sync_pts, values, side="right") - 1, 0)
            keys[:, camera_index] = sync_pts[key_index]
            pts[:, camera_index] = values
            observation[:, camera_index] = times
            valid[:, camera_index] = present

        if fallback_timeline:
            sentinel = np.iinfo(np.int64).min
            newest = np.max(np.where(valid, observation, sentinel), axis=1, keepdims=True)
            skew = np.subtract(newest, observation, where=valid, out=np.zeros_like(observation))
            valid &= skew <= self.profile.max_camera_skew_ns
        observation[~valid] = -1

        action_offsets = offsets[:, None] + self._horizon
        action_present = action_offsets < length
        actions = start + np.minimum(action_offsets, length - 1)
        return UnitPlan(unit, start + offsets, actions, action_present, tuple(members), pts, keys, observation,
                        valid, self._target_count(pack, start, length, offsets))
