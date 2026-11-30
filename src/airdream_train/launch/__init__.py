# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Launch layer: node supervisor, workers, CLI, Slurm template and packaging.

Modules (import them directly; this package imports none eagerly, and none imports torch or
JAX at module level):

- ``cli``: the ``airdream-train`` command (init, index, plan, package, submit, local, status)
- ``node``: the per-node supervisor started by the batch script (``python -m airdream_train.launch.node``)
- ``worker``: one PyTorch rank per GPU or one JAX controller per node (``python -m airdream_train.launch.worker``)
- ``package``: run index, code tree, archives, run specification, package publication
- ``local``: single-node CPU runs on gpu01 with the production code path
- ``status``: attempt verification (SUCCESS, job-status.txt, node archives, manifest digests)
- ``control``: supervisor-worker control channel and small atomic control files
- ``templates/job.sbatch``: the multi-node batch script; ``templates/run.toml``: the documented schema
"""

__all__ = ["cli", "control", "local", "node", "package", "status", "worker"]
