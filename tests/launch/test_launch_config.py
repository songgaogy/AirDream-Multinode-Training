# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""run.toml parsing, cluster-rule violations, scratch sizing and batch-script rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

from airdream_train.config import (
    ConfigError,
    RunConfig,
    account,
    parse_size,
    parse_slurm_time,
    scratch_plan,
)
from airdream_train.launch.cli import render_sbatch

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
PRODUCTION = ("airdream_torch", "airdream_jax")


def _config(tmp_path: Path, **overrides: str) -> RunConfig:
    text = (EXAMPLES / "airdream_torch" / "run.toml").read_text()
    for old, new in overrides.items():
        assert old in text, old
        text = text.replace(old, new)
    path = tmp_path / "run.toml"
    path.write_text(text)
    return RunConfig.load(path)


@pytest.mark.parametrize("example", [*PRODUCTION, "tarsamples_torch"])
def test_examples_parse_and_follow_the_rules(example):
    config = RunConfig.load(EXAMPLES / example / "run.toml")
    assert config.violations() == []
    assert config.run.entry_point == "train:build_training"
    assert "DRAFT" not in (EXAMPLES / example / "run.toml").read_text()


def test_template_parses_with_the_documented_schema():
    from airdream_train.launch.cli import _templates

    config = RunConfig.load(_templates() / "run.toml")
    assert config.violations() == []
    assert (config.slurm.nodes, config.slurm.gpus_per_node, config.train.parallel) == (3, 8, "hsdp")
    assert config.units == 8 and config.data.window == 8 and config.data.lookahead == 9


def test_user_is_expanded_in_paths(tmp_path):
    config = _config(tmp_path)
    assert config.destination == Path(f"/data/{account()}/airdream/airdream-torch")
    assert config.archive_root == Path("/data/AirDream-Dataset")
    config = _config(tmp_path, **{
        'archive_root = "/data/AirDream-Dataset"': 'archive_root = "/data/$USER/airdream/packs"',
    })
    assert config.archive_root == Path(f"/data/{account()}/airdream/packs")


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ({'mem = "720G"': 'mem = "741G"'}, "740G maximum"),
        ({'mem = "720G"': 'mem = "0"'}, "never be 0"),
        ({'mem = "720G"': 'mem = "0G"'}, "never be 0"),
        ({'tmp = "1000G"': ""}, "tmp is required"),
        ({'time = "2-00:00:00"': ""}, "time is required"),
        ({"nodes = 3": "nodes = 1", 'time = "2-00:00:00"': 'time = "3-00:00:01"'}, "at most 3 days"),
        ({'time = "2-00:00:00"': 'time = "10-00:00:01"'}, "at most 10 days"),
        ({"nodes = 3": "nodes = 7"}, "gpu02-gpu07"),
        ({"exclusive = true": "exclusive = false"}, "whole-node request must set exclusive"),
        ({"gpus_per_node = 8": "gpus_per_node = 4"}, "whole nodes"),
        ({"job_cap_bps = 500000000": "job_cap_bps = 600000000"}, "administrator-published"),
        ({"node_cap_bps = 500000000": "node_cap_bps = 600000000"}, "per-node limit"),
        ({'destination = "/data/$USER/airdream/airdream-torch"': 'destination = "/data/other/x"'}, "owned project"),
        ({'destination = "/data/$USER/airdream/airdream-torch"': 'destination = "/tmp/x"'}, "owned project"),
        ({'archive_root = "/data/AirDream-Dataset"': 'archive_root = "/tmp/packs"'}, "on Ceph"),
        ({"signal_lead_s = 357": "signal_lead_s = 90000000"}, "shorter than the time limit"),
    ],
)
def test_rule_violations_are_reported(tmp_path, override, message):
    problems = _config(tmp_path, **override).violations()
    assert any(message in problem for problem in problems), problems
    with pytest.raises(ConfigError, match="violates cluster rules"):
        render_sbatch(_config(tmp_path, **override))


@pytest.mark.parametrize(
    "override",
    [{"[slurm]": "[slurm]\nsignal = 'B:USR1@300'"}, {"[run]": "[run]\ncolour = 1"}, {"[train]": "[trainer]"},
     {"microbatch = 32": "microbatch = 30"}, {'backend = "torch"': 'backend = "tf"'},
     {'name = "airdream-torch"': 'name = "bad name"'}, {"count_lead = 2": "count_lead = 7"}],
)
def test_malformed_configuration_is_rejected(tmp_path, override):
    with pytest.raises(ConfigError):
        _config(tmp_path, **override)


def test_sizes_and_times():
    assert parse_size("720G", "mem") == 720 * 1024**3
    assert parse_size("500", "tmp") == 500 * 1024**2
    assert parse_slurm_time("3-00:00:00") == 3 * 86400
    assert parse_slurm_time("90") == 5400
    assert parse_slurm_time("1:30") == 90
    with pytest.raises(ConfigError):
        parse_slurm_time("tomorrow")


def test_scratch_plan_splits_tmp(tmp_path):
    config = _config(tmp_path)
    plan = scratch_plan(config, p95_pack_bytes=6 * 1024**3)
    parts = (plan.environment_bytes, plan.code_bytes, plan.data_bytes, plan.cache_bytes, plan.output_bytes,
             plan.headroom_bytes, plan.checkpoint_bytes)
    assert sum(parts) == plan.tmp_bytes and plan.fits
    assert plan.data_bytes >= (8 + 9 + 2) * 6 * 1024**3
    tight = scratch_plan(_config(tmp_path, **{'tmp = "1000G"': 'tmp = "100G"'}), p95_pack_bytes=6 * 1024**3)
    assert not tight.fits


@pytest.mark.parametrize(("nodes", "limit"), [(1, "3-00:00:00"), (2, "10-00:00:00")])
def test_sbatch_accepts_wall_time_at_the_node_limit(tmp_path, nodes, limit):
    config = _config(tmp_path, **{"nodes = 3": f"nodes = {nodes}", 'time = "2-00:00:00"': f'time = "{limit}"'})
    assert f"#SBATCH --time={limit}" in render_sbatch(config)


def test_single_node_scratch_plan_includes_full_input(tmp_path):
    config = _config(tmp_path, **{"nodes = 3": "nodes = 1"})
    plan = scratch_plan(config, p95_pack_bytes=1 << 30, total_pack_bytes=100 << 30, pack_count=100)
    assert plan.data_bytes > (100 << 30)


def test_sbatch_rendering(tmp_path):
    config = _config(tmp_path)
    script = render_sbatch(config)
    directives = [line for line in script.splitlines() if line.startswith("#SBATCH")]
    for expected in ("--partition=train", "--nodes=3", "--gres=gpu:8", "--cpus-per-task=152", "--mem=720G",
                     "--tmp=1000G", "--time=2-00:00:00", "--signal=USR1@357", "--exclusive", "--no-requeue"):
        assert f"#SBATCH {expected}" in directives, expected
    assert not any("B:" in line for line in directives)
    assert not any("--mem=0" in line or "--gpus=" in line for line in directives)
    assert "@GENERATOR@" not in script and "@SBATCH_DIRECTIVES@" not in script
    assert script.startswith("#!/bin/bash")
