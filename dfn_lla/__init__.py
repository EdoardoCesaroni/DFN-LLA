"""DFN-LLA: Derivative-Free Bilevel Optimization with Inexact Lower-Level Solutions.

A linesearch-based derivative-free optimization algorithm for bilevel problems
where the lower-level problem is solved with adaptive accuracy.

Reference
---------
E. Cesaroni, G. Liuzzi, S. Lucidi,
"Derivative-Free Bilevel Optimization with Inexact Lower-Level Solutions",

arXiv preprint arXiv:XXXX.XXXXX.

"""

from __future__ import annotations

import logging

from .config import BilevelConfig, SolverState, LowerLevelResult, OptimizationResult
from .solver import BilevelOptimizer
from .problem_library import get_problem_info

__all__ = [
    "BilevelConfig",
    "SolverState",
    "LowerLevelResult",
    "OptimizationResult",
    "BilevelOptimizer",
    "get_problem_info",
    "configure_logging",
]

__version__ = "1.0.0"


def configure_logging(verbosity: int = 1) -> None:
    """Set up console logging for the ``dfn_lla`` package.

    This is a convenience helper that maps the *verbosity* integer used
    by :class:`BilevelConfig` to standard Python :mod:`logging` levels:

    ====  ============  =====================================
    verb  Level         Content
    ====  ============  =====================================
    0     ``WARNING``   Only warnings and errors
    1     ``INFO``      Iteration banners, stopping, zeta updates
    2     ``DEBUG``     Solution vectors, step sizes
    >=3   ``DEBUG``     Line-search internals, cache entries
    ====  ============  =====================================

    Parameters
    ----------
    verbosity : int
        Desired verbosity level (same scale as ``BilevelConfig.verbosity``).
    """
    level = {
        0: logging.WARNING,
        1: logging.INFO,
    }.get(verbosity, logging.DEBUG)

    logger = logging.getLogger("dfn_lla")
    logger.setLevel(level)

    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        fmt = logging.Formatter("%(message)s")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    else:
        for h in logger.handlers:
            h.setLevel(level)
