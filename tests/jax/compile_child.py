# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Child process for the compilation tests: configure the cache, build a trainer, print its identity."""

from __future__ import annotations

import json
import sys

from airdream_train.jax.compile import configure_compilation

__all__ = ["main"]


def main() -> None:
    """``compile_child.py CACHE_DIR [IMPORT_DIR MANIFEST_SHA256]``."""
    settings = configure_compilation(sys.argv[1], platform="cpu",
                                     import_from=sys.argv[2] if len(sys.argv) > 2 else None,
                                     expected_manifest_sha256=sys.argv[3] if len(sys.argv) > 3 else None)
    import jax
    from jax_support import consumers, context, toy_training

    from airdream_train.jax.dist import single_process_topology
    from airdream_train.jax.trainer import JaxTrainer

    events: dict[str, int] = {}

    def listen(event: str, **_kwargs: object) -> None:
        events[event] = events.get(event, 0) + 1

    jax.monitoring.register_event_listener(listen)
    topology = single_process_topology(nodes=2)
    with JaxTrainer(context(topology, "hsdp"), toy_training(), consumers(8)) as trainer:
        trainer.step(0)
        print(json.dumps({"identity": trainer.identity, "fingerprint": trainer.fingerprint(),
                          "hits": events.get("/jax/compilation_cache/cache_hits", 0),
                          "misses": events.get("/jax/compilation_cache/cache_misses", 0),
                          "installed": settings["installed_cache"]}))


if __name__ == "__main__":
    main()
