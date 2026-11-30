# airdream-train

Multi-node training template for the AirDream GPU cluster (gpu02–gpu07, 8 × A800 per node). The package covers everything around the model:

- the input pipeline, Ceph → local scratch → RAM → GPU
- checkpointing and resume across Slurm allocations
- multi-node launch and NCCL checks

You bring the model, the optimizer and a masked loss.

Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University. MIT License.

## Install

```bash
uv venv .venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[torch]"        # or ".[jax]"; add "airdream" for LeRobot/AirDream data
```

On AirDream, use the [cluster installation instructions](AGENT_TRAINING.md) to select a CUDA 12 build for the compute nodes.

The core (`airdream_train.core`, `.pipeline`, `.datasets`) needs only NumPy. It never imports torch or JAX.

## Quick start

```bash
airdream-train init myrun --preset airdream-torch    # airdream-jax | tarsamples-torch
cd myrun && $EDITOR train.py run.toml
airdream-train index && airdream-train local --updates 20
airdream-train plan && airdream-train package --environment-prefix <env> --publish
airdream-train submit --version <version>
```

## Levels

| Level | You write | Example |
| --- | --- | --- |
| 1. AirDream / LeRobot v3 data | `build_training(ctx)` and `run.toml` | `examples/airdream_torch`, `examples/airdream_jax` |
| 2a. Your arrays as TAR shards | a conversion loop calling `write_shards` | `examples/tarsamples_torch` |
| 2b. Your own decoder | a `PackFormat` | `examples/custom_format` |
| 3. Primitives only | your own loop | `airdream_train.core` |

## Documentation

| File | Contents |
| --- | --- |
| [`AGENT_TRAINING.md`](AGENT_TRAINING.md) | User and agent guide: hardware, measured numbers, workflow, rules, Slurm requests |
| [`skills/airdream-multinode-training/`](skills/airdream-multinode-training/SKILL.md) | Agent skill with references: pitfalls, design insights, measurements, hardware, testing protocol, examples |
| [`docs/architecture.md`](docs/architecture.md) | Interface contract between subpackages, the CLI and `run.toml` |

## Layout

```
src/airdream_train/
  core/       index, sampler, spec, Ceph rate caps, stager, member views, topology,
              supervisor, stop agreement, checkpoint publisher, quota, NCCL check
  pipeline/   schema, PackFormat protocol, node producer, per-GPU shared-memory rings
  datasets/   airdream (LeRobot v3 packs), tarsamples (generic numpy samples)
  torch/      DDP / FSDP2 HSDP, async device feed, DCP checkpoints, trainer
  jax/        multi-controller init, hybrid mesh, device feed, AOT compilation, trainer
  launch/     node supervisor, worker, CLI, sbatch template, packaging
examples/  tests/  docs/  skills/
```

## Tests

```bash
PYTHONPATH=src python -m pytest tests     # CPU only; torch and JAX tests skip when absent
ruff check src tests examples
```
