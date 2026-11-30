# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Fixtures of the launch tests: toy shards written once per session."""

import sys
from pathlib import Path

import pytest

HERE = str(Path(__file__).resolve().parent)
if HERE not in sys.path:
    sys.path.insert(0, HERE)


@pytest.fixture(scope="session")
def shards(tmp_path_factory):
    """Toy TAR sample shards on local storage (the stand-in for the Ceph archive root)."""
    from _launch_helpers import write_toy_shards

    root = tmp_path_factory.mktemp("shards")
    write_toy_shards(root)
    return root


@pytest.fixture
def short(tmp_path_factory):
    """A short scratch root: multiprocessing sockets below it must fit the AF_UNIX path limit."""
    import shutil
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="l-"))
    yield root
    shutil.rmtree(root, ignore_errors=True)
