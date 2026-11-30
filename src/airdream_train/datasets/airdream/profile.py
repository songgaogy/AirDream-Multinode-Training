# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Robot sample profile, its schema, and the contracts of the AirDream LeRobot v3 sources."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass

from ...pipeline.schema import Field, SampleSchema

__all__ = ["DEFAULT_PROFILE", "NS", "SOURCES", "RobotProfile", "SourceProfile"]

NS = 1_000_000_000


@dataclass(frozen=True)
class RobotProfile:
    """What one anchor (sample) contains.

    History frames are requested at ``anchor time + offset`` and served by the
    latest frame at or before that time, at most ``max_age_ns`` old, so offsets
    defined on a 30 Hz grid convert to 15 and 20 Hz sources by the same rule.
    State is taken at the anchor; ``action_horizon`` future action slots follow it.
    """

    camera_roles: tuple[str, ...] = ("head", "left_wrist", "right_wrist")
    history_offsets_ns: tuple[int, ...] = (-(4 * NS // 30), 0)
    max_age_ns: int = 67_000_000
    max_camera_skew_ns: int = 20_000_000
    action_horizon: int = 16
    height: int = 224
    width: int = 224
    state_dim: int = 34
    action_dim: int = 34

    def __post_init__(self) -> None:
        object.__setattr__(self, "camera_roles", tuple(self.camera_roles))
        object.__setattr__(self, "history_offsets_ns", tuple(self.history_offsets_ns))
        if not self.camera_roles or len(set(self.camera_roles)) != len(self.camera_roles):
            raise ValueError("camera roles must be distinct and nonempty")
        if not self.history_offsets_ns or any(offset > 0 for offset in self.history_offsets_ns):
            raise ValueError("history offsets must be nonempty and nonpositive")
        if min(self.max_age_ns, self.max_camera_skew_ns) < 0:
            raise ValueError("invalid timestamp tolerances")
        if min(self.action_horizon, self.height, self.width, self.state_dim, self.action_dim) < 1:
            raise ValueError("profile dimensions must be positive")
        if self.state_dim != self.action_dim:
            raise ValueError("state and action share one output column space")

    def schema(self) -> SampleSchema:
        """Today's field names: frames, observation masks and times, state and actions with masks."""
        views = (len(self.camera_roles), len(self.history_offsets_ns))
        targets = (self.action_horizon, self.action_dim)
        return SampleSchema((
            Field("frames", (*views, self.height, self.width, 3), "uint8", 0),
            Field("observation_mask", views, "bool", False),
            Field("observation_ns", views, "int64", -1),
            Field("state", (self.state_dim,), "float32", 0),
            Field("state_mask", (self.state_dim,), "bool", False),
            Field("actions", targets, "float32", 0),
            Field("action_mask", targets, "bool", False),
        ))

    def to_dict(self) -> dict:
        return {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Mapping) -> RobotProfile:
        return cls(**dict(data))


DEFAULT_PROFILE = RobotProfile()


@dataclass(frozen=True)
class SourceProfile:
    """Contract of one source: its native fps, camera roles, and how stored vectors map to output columns.

    ``published_mask`` marks the stored dimensions that are valid;
    ``output_columns[i]`` is the output column of stored dimension ``i``.
    ``action_row_shift`` = 1 means the action of frame ``t`` is stored at row
    ``t - 1`` (the next absolute pose), as in FastUMI.
    """

    fps: int
    roles: tuple[str, ...]
    published_mask: tuple[int, ...]
    output_columns: tuple[int, ...]
    action_row_shift: int = 0

    def __post_init__(self) -> None:
        for name in ("roles", "published_mask", "output_columns"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if type(self.fps) is not int or self.fps < 1 or not self.roles:
            raise ValueError("a source needs a positive fps and camera roles")
        if len(self.published_mask) != len(self.output_columns) or self.action_row_shift not in (0, 1):
            raise ValueError("invalid source column mapping")

    def to_dict(self) -> dict:
        return {key: list(value) if isinstance(value, tuple) else value for key, value in asdict(self).items()}

    @classmethod
    def from_dict(cls, data: Mapping) -> SourceProfile:
        return cls(**dict(data))


_JOINT_MASK = tuple(int(i not in (6, 23)) for i in range(34))
_LEFT_POSE = tuple(range(7, 17))
_RIGHT_POSE = tuple(range(24, 34))
_ROLES = DEFAULT_PROFILE.camera_roles

SOURCES: dict[str, SourceProfile] = {
    "abc_130k_train": SourceProfile(30, _ROLES, _JOINT_MASK, tuple(range(34)), 0),
    "fastumi_100k_dual_arm_train": SourceProfile(20, ("left_wrist", "right_wrist"), (1,) * 20,
                                                 _LEFT_POSE + _RIGHT_POSE, 1),
    "fastumi_100k_single_arm_train": SourceProfile(20, ("right_wrist",), (1,) * 10, _RIGHT_POSE, 1),
    "galaxea_open_world_train": SourceProfile(15, _ROLES, _JOINT_MASK, tuple(range(34)), 0),
    "molmoact2_bimanual_yam_train": SourceProfile(30, _ROLES, _JOINT_MASK, tuple(range(34)), 0),
}
