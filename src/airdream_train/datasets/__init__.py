# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""Dataset adapters (numpy, av, pyarrow; never torch or JAX) and the pack-format registry."""

from __future__ import annotations

import importlib
import re
from collections.abc import Mapping

from ..pipeline.format import PackFormat

__all__ = ["FORMATS", "get_format"]

FORMATS = {
    "airdream": "airdream_train.datasets.airdream:LeRobotFormat",
    "tarsamples": "airdream_train.datasets.tarsamples:TarSampleFormat",
}
_REFERENCE = re.compile(r"[A-Za-z_][\w.]*:[A-Za-z_][\w.]*")


def get_format(name: str, options: Mapping | None = None) -> PackFormat:
    """Build a pack format from its registered name or a ``"package.module:Class"`` reference.

    ``options`` (the ``[data.options]`` table) are passed as keyword arguments.
    """
    reference = FORMATS.get(name, name)
    if _REFERENCE.fullmatch(reference) is None:
        raise ValueError(f"unknown pack format {name!r}; use {sorted(FORMATS)} or 'package.module:Class'")
    module_name, _, attribute = reference.partition(":")
    target: object = importlib.import_module(module_name)
    for part in attribute.split("."):
        target = getattr(target, part)
    if not callable(target):
        raise TypeError(f"pack format {reference} is not callable")
    fmt = target(**dict(options or {}))
    for method in ("schema", "prepare", "open"):
        if not callable(getattr(fmt, method, None)):
            raise TypeError(f"pack format {reference} lacks {method}()")
    if not isinstance(getattr(fmt, "name", None), str):
        raise TypeError(f"pack format {reference} lacks a name")
    return fmt
