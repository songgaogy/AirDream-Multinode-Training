# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""One of two CPU controllers on loopback: initialize, train, checkpoint, resume, or reject a mismatch."""

from __future__ import annotations

import json
import sys
from pathlib import Path

__all__ = ["main"]


def main() -> None:
    """``controller_child.py RANK PORT WORKDIR MODE`` with MODE ``train`` or ``mismatch``."""
    rank, port, work, mode = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    from airdream_train.jax.compile import configure_compilation

    configure_compilation(work / f"cache-{rank}", nodes=2, platform="cpu")
    from jax_support import consumers, context, toy_training

    from airdream_train.jax import trainer as trainer_module
    from airdream_train.jax.dist import initialize, shutdown

    topology = initialize(f"127.0.0.1:{port}", nodes=2, node_rank=rank, gpus_per_node=4, platform="cpu",
                          timeout_s=120)
    ctx = context(topology, "hsdp", work)
    result = {"rank": rank, "topology": topology.describe()}
    try:
        if mode == "mismatch":
            real = trainer_module.program_identity
            if rank == 1:
                trainer_module.program_identity = lambda programs, extra: real(programs, {**extra, "drift": 1})
            try:
                trainer_module.JaxTrainer(ctx, toy_training(), consumers(4, first_lane=4 * rank))
            except RuntimeError as error:
                result["rejected"] = str(error)
            print(json.dumps(result), flush=True)
            return
        lanes = consumers(4, first_lane=4 * rank, empty=frozenset({2}))
        with trainer_module.JaxTrainer(ctx, toy_training(), lanes, metrics_interval=1,
                                       mirror_cache=work / f"cache-{rank}") as trainer:
            result["agreement"] = trainer.agreement
            for update in range(2):
                trainer.step(update)
            future = trainer.save(work / "generation", 1)
            for update in range(2, 4):
                trainer.step(update)
            result["index"] = future.result()
            trainer.boundary()
            result["metrics"] = trainer.metrics()
            result["continued"] = trainer.fingerprint()
        lanes = consumers(4, start=2, first_lane=4 * rank, empty=frozenset({2}))
        with trainer_module.JaxTrainer(ctx, toy_training(), lanes) as resumed:
            result["restored"] = resumed.restore(work / "generation")
            for update in range(2, 4):
                resumed.step(update)
            result["resumed"] = resumed.fingerprint()
        print(json.dumps(result), flush=True)
    finally:
        shutdown()


if __name__ == "__main__":
    main()
