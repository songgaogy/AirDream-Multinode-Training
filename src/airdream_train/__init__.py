# SPDX-License-Identifier: MIT
# Maintained by AirDream group, Institute for AI Industry Research (AIR), Tsinghua University.
"""airdream-train: multi-node training template for the AirDream GPU cluster.

Importing this package never imports torch or JAX.
"""

from ._signature import GENERATOR, MAINTAINER

__version__ = "0.2.1"
__maintainer__ = MAINTAINER
__all__ = ["GENERATOR", "MAINTAINER", "__version__"]


def generator_tag() -> str:
    """Return the watermark string written into every run artifact."""
    return f"{GENERATOR} {__version__}"
