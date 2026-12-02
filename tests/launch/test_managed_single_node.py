"""Managed singleton submission, verified local packs and checkpoint handoff."""

import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
from _launch_helpers import make_run, write_toy_shards

from airdream_train.config import ConfigError, RunConfig
from airdream_train.core.checkpoint import CheckpointPublisher
from airdream_train.core.index import assign_packs
from airdream_train.core.rates import RateController
from airdream_train.core.sampler import Cursor
from airdream_train.core.staging import PackInput, PackStager, StagingError
from airdream_train.launch import node
from airdream_train.launch.cli import render_sbatch, submit_command
from airdream_train.launch.package import build_spec, load_index


@pytest.fixture
def single_run(tmp_path):
    shards = tmp_path / "shards"
    write_toy_shards(shards, samples=32)
    config = make_run(tmp_path / "run", "torch", shards)
    index = load_index(config)
    placement = assign_packs(index, 1, config.run.seed)
    archives = {"environment.tar.zst": "e" * 64, "code.tar.zst": "c" * 64}
    budgets = {"cpus_per_node": config.slurm.cpus_per_task, "memory_bytes": config.memory_budget_bytes,
               "scratch_bytes": config.scratch_budget_bytes,
               "pack_bytes": 1 << 30, "checkpoint_bytes": 1 << 30}
    return config, index, build_spec(config, index=index, assignment=placement, archives=archives, budgets=budgets)


def test_single_node_submit_pins_the_broker_manifest_without_opening_archives(single_run, tmp_path):
    config, index, spec = single_run
    script = tmp_path / "job.sbatch"
    script.write_text(render_sbatch(config))
    assert "#SBATCH --output=/scratch/jobs/%j/slurm.out" in script.read_text()
    spec.write(tmp_path / "run-spec.json")
    receipt = {"run_id": spec.run_id, "managed_single_node": 1, "run_spec_sha256": spec.digest,
               "archives": {name: {"bytes": 2048, "path": None} for name in spec.data["archives"]}}
    (tmp_path / "package.json").write_text(json.dumps(receipt))
    command = submit_command(config, version="v1", script=script, package_dir=tmp_path, dry_run=True)
    assert command[:6] == ["lab-submit", "--kind", "gpu", "--stage-manifest",
                           str(script.with_suffix(".stage.json")), "--"]
    assert "--nodes=1" in command
    assert "--output=/scratch/jobs/%j/slurm.out" in command
    stage = json.loads(script.with_suffix(".stage.json").read_text())
    assert stage["checkpoint_guard"] == {"root": "checkpoint", "latest": None}
    assert stage["publish_roots"]["attempt"].endswith("/attempts/%j")
    packs = {f"airdream/packs/{PackStager.pack_filename(pack.pack_id)}": pack for pack in index.packs}
    rows = {row["target"]: row for row in stage["inputs"]}
    assert len(rows) == len(packs) + 3
    assert rows["airdream/code.tar.zst"]["source"] == str(config.destination / "packages/v1/code.tar.zst")
    assert rows["airdream/environment.tar.zst"]["source"] == str(config.destination / "packages/v1/environment.tar.zst")
    for filename, pack in packs.items():
        row = rows[filename]
        assert (row["size"], row["sha256"]) == (pack.size, pack.sha256)

    config_path = config.root / "run.toml"
    config_path.write_text(config_path.read_text().replace("gpus_per_node = 1", "gpus_per_node = 2"))
    with pytest.raises(ConfigError, match="GPU count"):
        submit_command(RunConfig.load(config_path), version="v1", script=script, package_dir=tmp_path, dry_run=True)


def test_preverified_packs_are_used_in_place_and_never_fall_back_to_source(tmp_path):
    root = tmp_path / "airdream"
    directory = root / "packs"
    directory.mkdir(parents=True)
    pack = PackInput("valid", "unused.tar", 4, hashlib.sha256(b"pack").hexdigest())
    existing = directory / PackStager.pack_filename(pack.pack_id)
    existing.write_bytes(b"pack")
    with PackStager(root, root, 16, RateController(1, 3_000_000_000), preverified=True) as stager:
        stager.use_preverified([pack])
        assert stager.submit(pack).result() == existing
        with pytest.raises(StagingError, match="was not staged"):
            stager.submit(PackInput("unknown", "missing.tar", 1, "0" * 64))


def test_preverified_pack_mutation_is_rejected_before_training(tmp_path):
    root = tmp_path / "airdream"
    directory = root / "packs"
    directory.mkdir(parents=True)
    pack = PackInput("valid", "unused.tar", 4, hashlib.sha256(b"pack").hexdigest())
    existing = directory / PackStager.pack_filename(pack.pack_id)
    existing.write_bytes(b"bad!")
    with PackStager(root, root, 16, RateController(1, 3_000_000_000), preverified=True) as stager:
        with pytest.raises(StagingError, match="pinned digest"):
            stager.use_preverified([pack])


@pytest.mark.skipif(shutil.which("zstd") is None, reason="zstd is required")
def test_managed_checkpoint_publishes_object_then_manifest_and_restores_from_scratch(single_run, tmp_path,
                                                                                   monkeypatch):
    config, _, spec = single_run
    work = tmp_path / "work"
    attempt = work / "attempt"
    generation_directory = work / "generations/6"
    generation_directory.mkdir(parents=True)
    (generation_directory / "weights").write_bytes(b"completed checkpoint")
    attempt.mkdir()
    rate = RateController(1, 3_000_000_000)
    publisher = CheckpointPublisher(work / "publish", work / "published", rate, scratch_only=True)
    supervisor = node.NodeSupervisor(work=work, attempt=attempt, spec_sha256=spec.digest, coordinator="127.0.0.1",
                                     port=28001, attempt_id="1234")
    supervisor._managed = True
    supervisor._durable_destination = Path("/data/owner/experiment")
    calls = []

    def broker(source, root, destination, *, control=False, sha256=None):
        assert source.is_relative_to(work)
        digest = hashlib.sha256(source.read_bytes()).hexdigest()
        assert sha256 == digest
        calls.append((root, destination, control))
        return {"sha256": digest, "size": source.stat().st_size}

    monkeypatch.setattr(node, "managed_publish", broker)
    cursor = Cursor("0" * 64, 12, 6, (), ())
    receipt = supervisor._publish_generation(spec, config, publisher, node._Generation(6, cursor))
    assert calls == [("checkpoint", "attempts/1234/generation-00000000000000000006/slot-0.tar.zst", False),
                     ("checkpoint", "manifests/generation-00000000000000000006.json", True)]
    assert receipt["path"].startswith("/data/owner/experiment/runs/")
    supervisor.resume = publisher.manifest_path(spec.run_id, 6)
    supervisor.resume_sha256 = receipt["sha256"]
    recovered, restored = supervisor._restore(spec, publisher, "torch")
    assert recovered == cursor
    assert (restored / "weights").read_bytes() == b"completed checkpoint"
    supervisor.workers = [SimpleNamespace(ready=False), SimpleNamespace(ready=False)]
    first, second = supervisor.workers
    supervisor._handle(first, {"event": "ready"}, spec, config, None, publisher, None)
    assert restored.is_dir()
    supervisor._handle(second, {"event": "ready"}, spec, config, None, publisher, None)
    assert not restored.exists() and not (work / "restored").exists()
    assert supervisor.resume.is_file()
