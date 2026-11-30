# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Verify scheduler status when Slurm accounting is enabled or unavailable."""

from subprocess import CompletedProcess, TimeoutExpired
from unittest.mock import Mock

import pytest

from airdream_train.launch.status import _slurm_record


def test_slurm_status_uses_accounting_when_available():
    runner = Mock(return_value=CompletedProcess([], 0, "COMPLETED|0:0\n", ""))
    assert _slurm_record("42", runner) == "COMPLETED|0:0"
    assert runner.call_count == 1
    assert runner.call_args.args[0][:3] == ["sacct", "-j", "42"]


@pytest.mark.parametrize(("controller", "expected"), [
    (CompletedProcess([], 0, "JobId=42 JobState=COMPLETED ExitCode=0:0\n", ""), "COMPLETED|0:0"),
    (CompletedProcess([], 0, "JobId=42 JobState=FAILED ExitCode=1:0\n", ""), "FAILED|1:0"),
    (CompletedProcess([], 1, "", "Invalid job id specified"), None),
])
def test_slurm_status_uses_controller_when_accounting_is_disabled(controller, expected):
    accounting = CompletedProcess([], 1, "", "Slurm accounting storage is disabled")
    runner = Mock(side_effect=[accounting, controller])
    assert _slurm_record("42", runner) == expected
    assert runner.call_args.args[0] == ["scontrol", "show", "job", "-o", "42"]


@pytest.mark.parametrize("accounting_error", [FileNotFoundError("sacct"), TimeoutExpired("sacct", 30)])
def test_slurm_status_uses_controller_when_accounting_command_fails(accounting_error):
    controller = CompletedProcess([], 0, "JobId=42 JobState=COMPLETED ExitCode=0:0\n", "")
    runner = Mock(side_effect=[accounting_error, controller])
    assert _slurm_record("42", runner) == "COMPLETED|0:0"
    assert runner.call_args.args[0] == ["scontrol", "show", "job", "-o", "42"]
