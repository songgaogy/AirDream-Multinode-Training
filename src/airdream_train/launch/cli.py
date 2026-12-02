# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""The ``airdream-train`` command line: init, index, plan, package, submit, local, status.

Typical sequence on gpu01::

    airdream-train init my-run --preset airdream-torch     # copy an example
    airdream-train index                                    # run index + assignment
    airdream-train plan                                     # resources, scratch, CPU layout, rule check
    airdream-train local --updates 20                       # CPU smoke run with the production code path
    airdream-train package --environment /data/$USER/envs/torch.tar.zst --publish
    airdream-train submit --version VERSION                 # lab-submit --kind gpu
    airdream-train status --job JOB                         # SUCCESS, job-status.txt, manifest digests
    airdream-train submit --version VERSION --resume-latest # chain the next attempt

Every command reads ``run.toml`` in the current directory unless ``--config`` names another.
"""

from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Sequence
from importlib import resources
from pathlib import Path

from .. import generator_tag
from ..config import ConfigError, RunConfig, format_bytes, scratch_plan

__all__ = ["PRESETS", "design_layout", "main", "render_sbatch"]

PRESETS = ("airdream-torch", "airdream-jax", "tarsamples-torch")


def _templates() -> Path:
    return Path(str(resources.files("airdream_train.launch") / "templates"))


def render_sbatch(config: RunConfig) -> str:
    """The batch script with this run's ``#SBATCH`` directives (validates the cluster rules first)."""
    problems = config.violations()
    if problems:
        raise ConfigError("the run violates cluster rules:\n  " + "\n  ".join(problems))
    name = "single-node.sbatch" if config.slurm.nodes == 1 else "job.sbatch"
    template = (_templates() / name).read_text()
    script = template.replace("@SBATCH_DIRECTIVES@", "\n".join(config.sbatch_directives()))
    return script.replace("@GENERATOR@", generator_tag())


def design_layout(config: RunConfig):
    """The CPU layout on the design topology (NUMA 0-3 with 24/14/24/14 cores, two GPUs each, bond1 on 2).

    Shared placements use the first ``ceil(G / 2)`` domains with an even share of the CPU grant;
    the supervisor computes the real layout on each node from sysfs and the Slurm grant.
    """
    from ..core.topology import Gpu, NodeTopology
    from .node import fit_layout

    slurm = config.slurm
    full = slurm.exclusive and slurm.gpus_per_node == 8
    domains = 4 if full else max(1, math.ceil(slurm.gpus_per_node / 2))
    cores = [24, 14, 24, 14] if full else [max(1, slurm.cpus_per_task // 2 // domains)] * domains
    cpu_numa, cpu_core, core = {}, {}, 0
    for numa, count in enumerate(cores):
        for _ in range(count):
            for cpu in (core, core + 76):
                cpu_numa[cpu], cpu_core[cpu] = numa, core
            core += 1
    distances = {numa: tuple(10 if numa == other else 20 for other in range(len(cores))) for numa in range(len(cores))}
    gpus = tuple(Gpu(ordinal, f"0000:{ordinal + 1:02x}:00.0", ordinal // 2) for ordinal in range(slurm.gpus_per_node))
    topology = NodeTopology(cpu_numa, cpu_core, distances, gpus, {}, 2 if full else None)
    return fit_layout(topology, sorted(cpu_numa), config.run.backend)


def _config(args: argparse.Namespace) -> RunConfig:
    path = Path(args.config)
    if not path.is_file():
        raise ConfigError(f"no run configuration at {path}")
    return RunConfig.load(path)


# -------------------------------------------------------------------------------- commands


def cmd_init(args: argparse.Namespace) -> int:
    source = _templates() / "presets" / args.preset
    target = Path(args.directory)
    if target.exists() and any(target.iterdir()):
        raise ConfigError(f"{target} exists and is not empty")
    shutil.copytree(source, target, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    print(f"Copied the {args.preset} preset to {target}. Next: edit run.toml ([run] name, [data] archive_root, "
          "[checkpoint] destination), then `airdream-train index` and `airdream-train plan`.")
    return 0


def cmd_index(args: argparse.Namespace) -> int:
    from .package import build_run_index

    config = _config(args)
    started = time.monotonic()
    receipt = build_run_index(config)
    stats = receipt["statistics"]
    print(f"run index {config.index_path} sha256 {receipt['index_sha256']}")
    print(f"  {stats['packs']} packs, {stats['samples']} samples, {stats['units']} units of C = {stats['chunk']}; "
          f"packs total {format_bytes(stats['total_bytes'])}, p95 {format_bytes(stats['p95_bytes'])}, "
          f"max {format_bytes(stats['max_bytes'])}")
    slots = receipt["assignment"]["slots"]
    print(f"  assignment for {len(slots)} nodes sha256 {receipt['assignment_sha256']}: "
          f"{', '.join(str(len(slot)) for slot in slots)} packs per node ({time.monotonic() - started:.1f} s)")
    return 0


def cmd_plan(args: argparse.Namespace) -> int:
    from ..core.index import assign_packs
    from ..core.rates import rate_caps
    from .package import load_index, pack_statistics

    config = _config(args)
    slurm, train, data = config.slurm, config.train, config.data
    world = slurm.nodes * slurm.gpus_per_node
    print(f"run {config.run.name}: {config.run.backend} {train.parallel}, {slurm.nodes} x {slurm.gpus_per_node} GPUs; "
          f"global batch {train.microbatch} x {train.accumulation} x {world} = "
          f"{train.microbatch * train.accumulation * world} samples per update; updates 1..{train.updates}, "
          f"checkpoint every {train.checkpoint_every}")
    problems = config.violations()
    print("\nSlurm request (lab-submit --kind gpu):")
    for line in config.sbatch_directives():
        print(f"  {line}")
    p95 = None
    stats = {}
    if config.index_path.is_file():
        index = load_index(config)
        stats = pack_statistics(index)
        p95 = stats["p95_bytes"]
        assignment = assign_packs(index, slurm.nodes, config.run.seed)
        per_node = [sum(index.pack(pack_id).size for pack_id in slot) for slot in assignment.slots]
        print(f"\nData: {data.format} from {config.archive_root}; {stats['packs']} packs "
              f"({format_bytes(stats['total_bytes'])}, p95 {format_bytes(p95)}); per node "
              f"{', '.join(format_bytes(size) for size in per_node)}")
        print(f"  sampler W={data.window} L={data.lookahead} S={data.streams} C={data.chunk} "
              f"units/device={config.units}")
    else:
        print(f"\nData: no index at {config.index_path} yet (run `airdream-train index`); "
              "scratch sizing assumes 6 GiB packs")
    if slurm.tmp is not None:
        plan = scratch_plan(config, p95_pack_bytes=p95 or 6 * 1024**3,
                            total_pack_bytes=stats.get("total_bytes", 0), pack_count=stats.get("packs", 0))
        print("\nScratch per node (env + code + data + checkpoint + caches + 5% headroom <= --tmp):")
        for line in plan.lines():
            print(line)
        if not plan.fits:
            problems.append("[slurm] tmp leaves no checkpoint space; raise --tmp or lower the data budget")
    try:
        layout, kind = design_layout(config)
        print(f"\nCPU layout per node ({kind} roles on the design topology; recomputed from sysfs and the grant "
              "at launch):")
        for numa, roles in layout.table().items():
            print(f"  NUMA {numa}: " + ", ".join(f"{role} {count}" for role, count in sorted(roles.items())))
    except ValueError as error:
        problems.append(f"CPU layout: {error}")
    caps = rate_caps(slurm.nodes, None, job_cap_override_bps=min(config.ceph.job_cap_bps, slurm.nodes * 500_000_000))
    node_cap = min(caps[1], config.ceph.node_cap_bps)
    print(f"\nCeph: job cap {caps[0] / 1e6:.0f} MB/s, node cap {node_cap / 1e6:.1f} MB/s (staging and checkpoint "
          f"uploads share it), quiet p95 {config.ceph.quiet_p95_ms} ms")
    if p95 and slurm.nodes == 1:
        total = stats["total_bytes"]
        print(f"  stage all {stats['packs']} packs ({format_bytes(total)}) before training, "
              f"about {total / node_cap:.0f} s at the node cap")
    elif p95:
        print(f"  first window: {data.window} packs, about {data.window * p95 / node_cap:.0f} s at the node cap")
    retention = "durable retention on gpu01" if slurm.nodes == 1 else f"keep {config.checkpoint.keep}"
    print(f"Checkpoints: {config.destination}/runs/{config.run.name}, {retention}, "
          f"signal USR1 {slurm.signal_lead_s} s before the time limit")
    if problems:
        print("\nRule check FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nRule check passed.")
    return 0


def cmd_package(args: argparse.Namespace) -> int:
    from .package import make_package, publish_package

    config = _config(args)
    version = args.version or f"{config.run.name}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    output = Path(args.output) if args.output else config.root / ".airdream-build" / version
    receipt = make_package(config, output, environment=Path(args.environment) if args.environment else None,
                           environment_prefix=Path(args.environment_prefix) if args.environment_prefix else None,
                           version=version)
    archives = receipt["archives"]
    print(f"package {version} in {output}")
    print(f"  run-spec.json sha256 {receipt['run_spec_sha256']}")
    for name, row in archives.items():
        print(f"  {name}: {format_bytes(row['bytes'])} (expanded {format_bytes(row['expanded_bytes'])}) "
              f"sha256 {row['sha256']}" + (f" at {row['path']}" if row.get("path") else ""))
    print(f"  scratch: data {format_bytes(receipt['scratch']['data_bytes'])}, "
          f"checkpoint {format_bytes(receipt['scratch']['checkpoint_bytes'])}")
    if args.publish:
        target = publish_package(output, config.destination)
        print(f"published {target}")
    else:
        print("review the package, then rerun with --publish (or publish_package) to copy it to Ceph")
    return 0


def submit_command(config: RunConfig, *, version: str, script: Path, resume: tuple[str, str] | None = None,
                   updates: int | None = None, dependency: str | None = None,
                   package_dir: Path | None = None, dry_run: bool = False) -> list[str]:
    """The ``lab-submit`` command line of one attempt.

    The package receipt comes from ``package_dir`` (a local build directory) or, when it is ``None``,
    from the published ``<destination>/packages/<version>``.
    """
    from .control import read_json

    package = config.destination / "packages" / version
    package_source = package_dir or package
    receipt = read_json(package_source / "package.json")
    if receipt["run_id"] != config.run.name:
        raise ConfigError(f"package {version} belongs to run {receipt['run_id']!r}")
    environment = receipt["archives"]["environment.tar.zst"]["path"]
    stage = None
    if config.slurm.nodes == 1:
        from .managed import stage_manifest

        if environment is None or not Path(environment).is_relative_to("/data"):
            environment = str(package / "environment.tar.zst")
        stage = script.with_suffix(".stage.json")
        stage_manifest(config, package, package_source, receipt, environment, resume, stage, dry_run=dry_run)
    elif environment is None:
        environment = str(package_source / "environment.tar.zst")
    return _command(config, version, script, receipt["run_spec_sha256"], environment, resume, updates, dependency, stage)


def _command(config: RunConfig, version: str, script: Path, spec_sha: str, environment: str,
             resume: tuple[str, str] | None, updates: int | None, dependency: str | None,
             stage: Path | None = None) -> list[str]:
    command = ["lab-submit", "--kind", "gpu"]
    if config.slurm.nodes == 1:
        command += ["--stage-manifest", str(stage) if stage else "<STAGE_MANIFEST from package>"]
    command += ["--", "--parsable"]
    if config.slurm.nodes == 1:
        command.extend(line.removeprefix("#SBATCH ") for line in config.sbatch_directives())
    if dependency:
        command.append(f"--dependency={dependency}")
    command += [str(script), str(config.destination), version, spec_sha]
    if config.slurm.nodes != 1:
        command += ["--environment", environment]
    if resume is not None:
        command += ["--resume", *resume]
    if updates is not None:
        command += ["--updates", str(updates)]
    return command


def cmd_submit(args: argparse.Namespace) -> int:
    from ..core.digest import sha256_file
    from .local import latest_manifest

    config = _config(args)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.version):
        raise ConfigError("invalid package version")
    script_text = render_sbatch(config)
    scripts = config.root / ".airdream-build" / "sbatch"
    scripts.mkdir(parents=True, exist_ok=True)
    suffix = uuid.uuid4().hex[:12]
    script = scripts / f"{args.version}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}-{suffix}.sbatch"
    script.write_text(script_text)
    resume = None
    if args.resume_latest:
        manifest = latest_manifest(config.destination, config.run.name)
        if manifest is None:
            raise ConfigError(f"run {config.run.name} has no committed generation to resume")
        resume = (str(manifest), sha256_file(manifest))
    elif args.resume:
        resume = (args.resume[0], args.resume[1])
    local = Path(args.package_dir) if args.package_dir else config.root / ".airdream-build" / args.version
    if args.dry_run and not (local / "package.json").is_file():
        # Nothing is read from Ceph on a dry run: pins of an unbuilt package stay placeholders.
        command = _command(config, args.version, script, "<RUN_SPEC_SHA256 from `package`>",
                           f"{config.destination}/packages/{args.version}/environment.tar.zst", resume,
                           args.updates, args.dependency)
    else:
        command = submit_command(config, version=args.version, script=script, resume=resume,
                                 updates=args.updates, dependency=args.dependency,
                                 package_dir=local if args.dry_run else None, dry_run=args.dry_run)
    print("rendered", script)
    print(" ".join(command))
    if args.dry_run:
        return 0
    if config.slurm.nodes != 1:
        (config.destination / "logs").mkdir(parents=True, exist_ok=True)
    environment = {key: value for key, value in os.environ.items() if key not in ("BASH_ENV", "ENV")}
    result = subprocess.run(command, env=environment, capture_output=True, text=True, check=False)
    sys.stdout.write(result.stdout)
    sys.stderr.write(result.stderr)
    if result.returncode == 0:
        job = result.stdout.strip().split(";")[0]
        print(f"submitted job {job}; attempt {config.destination}/attempts/{job}; "
              f"verify with `airdream-train status --job {job}`")
    return result.returncode


def cmd_local(args: argparse.Namespace) -> int:
    from .local import prepare_local, run_local

    config = _config(args)
    run = prepare_local(
        config, devices=args.devices, root=Path(args.root) if args.root else None,
        work=Path(args.work) if args.work else None, ceph=Path(args.ceph) if args.ceph else None,
        archive_root=Path(args.archive_root) if args.archive_root else None, attempt_id=args.attempt_id,
        resume=args.resume, updates=args.updates, checkpoint_every=args.checkpoint_every)
    print(f"local attempt {run.attempt_id}: work {run.work}, Ceph stand-in {run.ceph}", flush=True)
    status = run_local(run)
    print(f"local attempt {run.attempt_id} exited {status}; verify with "
          f"`airdream-train status {run.attempt}`", flush=True)
    return status


def cmd_status(args: argparse.Namespace) -> int:
    from .status import format_status, verify_attempt

    if args.attempt:
        attempt = Path(args.attempt)
    else:
        if not args.job:
            raise ConfigError("name an attempt directory or --job JOB")
        attempt = _config(args).destination / "attempts" / args.job
    status = verify_attempt(attempt, verify_objects=args.verify_objects)
    print(format_status(status), end="")
    if status.ok and "manifest" in status:
        manifest = status["manifest"]
        print(f"  resume with: airdream-train submit --version VERSION --resume {manifest['path']} "
              f"{manifest['sha256']}")
    return 0 if status.ok else 1


# ------------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="airdream-train", description="Multi-node training template for the AirDream GPU cluster.",
        epilog="Rules: /etc/cluster/AGENTS_SERVER.md. Configuration: run.toml (see `init`).")
    parser.add_argument("--version", action="version", version=generator_tag())
    commands = parser.add_subparsers(dest="command", required=True)

    def with_config(sub: argparse.ArgumentParser) -> argparse.ArgumentParser:
        sub.add_argument("--config", default="run.toml", help="run configuration (default: ./run.toml)")
        return sub

    init = commands.add_parser("init", help="copy an example run directory")
    init.add_argument("directory")
    init.add_argument("--preset", choices=PRESETS, required=True)
    init.set_defaults(handler=cmd_init)

    with_config(commands.add_parser("index", help="build the run index and pack assignment")).set_defaults(
        handler=cmd_index)
    with_config(commands.add_parser("plan", help="print resources, scratch sizing, CPU layout and the rule check"
                                    )).set_defaults(handler=cmd_plan)

    package = with_config(commands.add_parser("package", help="build environment and code archives and the run spec"))
    source = package.add_mutually_exclusive_group(required=True)
    source.add_argument("--environment", help="existing environment .tar.zst (an owned archive on Ceph is referenced)")
    source.add_argument("--environment-prefix", help="relocatable environment directory to archive")
    package.add_argument("--version", help="package version (default: <name>-<UTC time>)")
    package.add_argument("--output", help="local build directory (default: .airdream-build/<version>)")
    package.add_argument("--publish", action="store_true", help="copy the package to <destination>/packages/")
    package.set_defaults(handler=cmd_package)

    submit = with_config(commands.add_parser("submit", help="render the batch script and run lab-submit --kind gpu"))
    submit.add_argument("--version", required=True, help="published package version")
    group = submit.add_mutually_exclusive_group()
    group.add_argument("--resume", nargs=2, metavar=("MANIFEST", "SHA256"), help="committed generation manifest")
    group.add_argument("--resume-latest", action="store_true", help="resume from the run's newest manifest")
    submit.add_argument("--updates", type=int, help="override [train] updates for this attempt")
    submit.add_argument("--dependency", help="Slurm dependency, e.g. afterok:JOB")
    submit.add_argument("--package-dir", help="local package build directory (dry runs; default "
                        ".airdream-build/<version>)")
    submit.add_argument("--dry-run", action="store_true", help="render the script and print the command only")
    submit.set_defaults(handler=cmd_submit)

    local = with_config(commands.add_parser("local", help="single-node CPU run on gpu01 (smoke test)"))
    local.add_argument("--devices", type=int, default=2, help="CPU devices (torch gloo ranks or JAX host devices)")
    local.add_argument("--root", help="directory for scratch and the Ceph stand-in (default: a new temp dir)")
    local.add_argument("--work", help="new scratch work directory")
    local.add_argument("--ceph", help="local directory standing in for the Ceph project")
    local.add_argument("--archive-root", help="local archive root (default: [data.index] local_root)")
    local.add_argument("--attempt-id", help="attempt identifier (default: local-<random>)")
    local.add_argument("--resume", help="committed manifest path, or 'latest' in the Ceph stand-in")
    local.add_argument("--updates", type=int, help="override [train] updates")
    local.add_argument("--checkpoint-every", type=int, help="override [train] checkpoint_every")
    local.set_defaults(handler=cmd_local)

    status = with_config(commands.add_parser("status", help="verify SUCCESS, job-status.txt and manifest digests"))
    status.add_argument("attempt", nargs="?", help="attempt directory")
    status.add_argument("--job", help="Slurm job ID (attempt below [checkpoint] destination)")
    status.add_argument("--verify-objects", action="store_true", help="re-read and hash every checkpoint object")
    status.set_defaults(handler=cmd_status)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the ``airdream-train`` console script."""
    args = build_parser().parse_args(argv)
    try:
        return args.handler(args)
    except (ConfigError, FileExistsError, FileNotFoundError) as error:
        print(f"airdream-train: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
