# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Test fixtures: checked-in data (``h264/``, ``airdream/``), their generators and test helpers."""

from pathlib import Path

__all__ = ["AIRDREAM", "FIXTURES", "H264"]

FIXTURES = Path(__file__).resolve().parent
H264 = FIXTURES / "h264"
AIRDREAM = FIXTURES / "airdream"
