# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Level 2a: convert a toy numpy dataset to TAR shards and build the run index.

Run on gpu01 in this directory::

    python make_shards.py                 # writes shards/shard-*.tar and run-index.rpi
    airdream-train local --updates 20     # CPU smoke run from the local shards
    # then copy shards/ unchanged to [data] archive_root on Ceph and package / submit as usual

Replace ``toy_samples`` with a loop over your own data: each sample is a mapping from field
name to a numpy array of the shape and dtype declared in ``[data.options] schema``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from airdream_train.config import RunConfig
from airdream_train.datasets.tarsamples import write_shards
from airdream_train.launch.package import build_run_index

__all__ = ["toy_samples"]


def toy_samples(count: int, seed: int = 0) -> Iterator[dict[str, np.ndarray]]:
    """A noisy linear regression: 16 features, 4 targets, about 10% of the targets masked."""
    rng = np.random.default_rng(seed)
    weights = rng.standard_normal((16, 4)).astype(np.float32) / 4
    for _ in range(count):
        x = rng.standard_normal(16, dtype=np.float32)
        y = x @ weights + 0.01 * rng.standard_normal(4, dtype=np.float32)
        yield {"x": x, "y": y.astype(np.float32), "mask": rng.random(4) < 0.9}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("run.toml"))
    parser.add_argument("--samples", type=int, default=4096)
    parser.add_argument("--shard-bytes", type=int, default=256_000, help="target shard size (use ~3 GB for real data)")
    args = parser.parse_args()
    config = RunConfig.load(args.config)
    root = config.path(config.data.index.local_root or "shards")
    shards = write_shards(toy_samples(args.samples), root, config.data.options["schema"],
                          target_bytes=args.shard_bytes)
    receipt = build_run_index(config)
    print(f"wrote {len(shards)} shards below {root}; run index {config.index_path} "
          f"({receipt['statistics']['samples']} samples) sha256 {receipt['index_sha256']}")
    print(f"before submitting, copy {root}/ unchanged to {config.archive_root}/")


if __name__ == "__main__":
    main()
