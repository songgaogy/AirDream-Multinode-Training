# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""AirDream LeRobot v3 packs: catalogs, MP4 sample tables, preparation, planning and decoding.

``LeRobotFormat`` is the pack format registered as ``"airdream"``. Its schema
(:class:`RobotProfile`) keeps today's names: ``frames`` uint8
``(cameras, history, H, W, 3)``, ``observation_mask``, ``observation_ns``
(fill -1), ``state``, ``state_mask``, ``actions`` and ``action_mask``.
Optional dependencies (``av``, ``pyarrow``) are imported only when used.
"""

from .catalog import (
    ABC_DISCREPANT_PACK_IDS,
    AirDreamEpisode,
    AirDreamSnapshot,
    AnchorRange,
    NormalizedSnapshot,
    build_airdream_index,
    build_normalized_index,
    select_packs,
)
from .format import LeRobotFormat, LeRobotReader
from .profile import DEFAULT_PROFILE, SOURCES, RobotProfile, SourceProfile

__all__ = [
    "ABC_DISCREPANT_PACK_IDS",
    "DEFAULT_PROFILE",
    "SOURCES",
    "AirDreamEpisode",
    "AirDreamSnapshot",
    "AnchorRange",
    "LeRobotFormat",
    "LeRobotReader",
    "NormalizedSnapshot",
    "RobotProfile",
    "SourceProfile",
    "build_airdream_index",
    "build_normalized_index",
    "select_packs",
]
