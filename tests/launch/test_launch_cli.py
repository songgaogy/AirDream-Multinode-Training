# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""The ``airdream-train`` command line: help, init, index, plan, submit --dry-run (no Slurm, no Ceph)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from _launch_helpers import Cli

from airdream_train.launch.cli import PRESETS, main

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
SOURCES = {"airdream-torch": "airdream_torch", "airdream-jax": "airdream_jax", "tarsamples-torch": "tarsamples_torch"}


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    text = capsys.readouterr().out
    for command in ("init", "index", "plan", "package", "submit", "local", "status"):
        assert command in text


def test_console_script_module_runs(tmp_path):
    result = Cli(tmp_path).run("--help")
    assert result.returncode == 0 and "airdream-train" in result.stdout


@pytest.mark.parametrize("preset", PRESETS)
def test_init_copies_the_example(tmp_path, preset):
    target = tmp_path / "run"
    assert main(["init", str(target), "--preset", preset]) == 0
    source = EXAMPLES / SOURCES[preset]
    for name in ("run.toml", "train.py"):
        assert (target / name).read_bytes() == (source / name).read_bytes()
    assert main(["init", str(target), "--preset", preset]) == 2        # refuses a non-empty directory


def test_plan_on_a_production_example(tmp_path):
    shutil.copytree(EXAMPLES / "airdream_torch", tmp_path / "run")
    result = Cli(tmp_path / "run").run("plan")
    assert result.returncode == 0, result.stdout + result.stderr
    for text in ("--mem=720G", "--tmp=1000G", "--signal=USR1@357", "Scratch per node", "NUMA 0:",
                 "job cap 500 MB/s", "Rule check passed"):
        assert text in result.stdout, text
    assert "B:USR1" not in result.stdout


def test_plan_rejects_rule_violations(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(EXAMPLES / "airdream_torch", run)
    text = (run / "run.toml").read_text()
    (run / "run.toml").write_text(text.replace('mem = "720G"', 'mem = "0"').replace('tmp = "1000G"', "")
                                  .replace('time = "2-00:00:00"', 'time = "11-00:00:00"'))
    result = Cli(run).run("plan")
    assert result.returncode == 1
    for text in ("never be 0", "tmp is required", "at most 10 days", "Rule check FAILED"):
        assert text in result.stdout, text


def test_submit_dry_run_renders_the_script_and_the_lab_submit_command(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(EXAMPLES / "airdream_torch", run)
    result = Cli(run).run("submit", "--version", "v1", "--updates", "100", "--dry-run")
    assert result.returncode == 0, result.stdout + result.stderr
    command = result.stdout.splitlines()[-1]
    assert command.startswith("lab-submit --kind gpu -- --parsable ")
    assert " v1 " in command and "--updates 100" in command and "--resume" not in command
    (script,) = (run / ".airdream-build" / "sbatch").glob("v1-*.sbatch")
    text = script.read_text()
    assert "#SBATCH --signal=USR1@357" in text and "#SBATCH --mem=720G" in text
    assert not any(token in text for token in ("@SBATCH_DIRECTIVES@", "@GENERATOR@"))
    # gpu05–gpu07 install Slurm outside the system PATH. Set it before calling scontrol or srun.
    slurm_path = text.index("export PATH=/opt/slurm-21.08.5/bin:$PATH")
    assert slurm_path < text.index('scontrol show job -o "$SLURM_JOB_ID"') < text.index('srun --nodes="$nodes"')


def test_submit_refuses_a_violating_run_even_for_a_dry_run(tmp_path):
    run = tmp_path / "run"
    shutil.copytree(EXAMPLES / "airdream_torch", run)
    (run / "run.toml").write_text((run / "run.toml").read_text().replace('mem = "720G"', 'mem = "800G"'))
    result = Cli(run).run("submit", "--version", "v1", "--dry-run")
    assert result.returncode == 2 and "740G" in result.stderr
    assert not (run / ".airdream-build").exists()
