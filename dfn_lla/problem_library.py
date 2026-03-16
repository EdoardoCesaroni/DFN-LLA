"""Problem library for the BOLIB bilevel optimization test set.

This module provides metadata for 160+ bilevel test problems from the
BOLIB collection, including problem dimensions, best-known objective
values, and default starting points.  Static problem data is stored in
``problems.json`` (shipped with the package); the few *OptimalControl*
problems that require dynamic loading are handled separately.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
from typing import Any, Callable, List, Tuple, Union

import numpy as np

# ---------------------------------------------------------------------------
# Lazy-loaded problem catalogue
# ---------------------------------------------------------------------------

_CATALOGUE: dict[str, dict[str, Any]] | None = None
_INDEX_MAP: dict[int, str] | None = None


def _load_catalogue() -> None:
    """Load ``problems.json`` once and build the integer-index mapping."""
    global _CATALOGUE, _INDEX_MAP
    json_path = os.path.join(os.path.dirname(__file__), "problems.json")
    with open(json_path, "r") as fh:
        _CATALOGUE = json.load(fh)
    _INDEX_MAP = {v["index"]: name for name, v in _CATALOGUE.items()}


def _resolve_name(prob_no_name: int | str) -> str:
    """Return the canonical problem name from an int index or string key."""
    if _CATALOGUE is None:
        _load_catalogue()
    assert _CATALOGUE is not None and _INDEX_MAP is not None  # for mypy

    if isinstance(prob_no_name, int):
        name = _INDEX_MAP.get(prob_no_name)
        if name is not None:
            return name
    elif isinstance(prob_no_name, str):
        if prob_no_name in _CATALOGUE:
            return prob_no_name
    raise ValueError(
        f"Unknown problem: {prob_no_name!r}. "
        "Use an integer index (1\u2013161) or a valid BOLIB problem name."
    )


# ---------------------------------------------------------------------------
# OptimalControl (dynamic) problems
# ---------------------------------------------------------------------------

def _load_optimal_control(
    prob_name: str,
) -> Tuple[Callable, List[int], np.ndarray, List[Any]]:
    """Dynamically load an OptimalControl problem by module name.

    The module must reside under
    ``test_problems/OptimalControl/StronglyConvex/``
    and expose ``OptimalControl_data``, ``rate``, and a callable with
    the same name as the module.
    """
    oc_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__),
                     "..", "test_problems", "OptimalControl", "StronglyConvex")
    )
    if oc_dir not in sys.path:
        sys.path.insert(0, oc_dir)

    mod = importlib.import_module(prob_name)
    oc_data_fn: Callable = getattr(mod, "OptimalControl_data")
    rate: float = getattr(mod, "rate")
    prob_fn: Callable = getattr(mod, prob_name)

    data = oc_data_fn(rate)
    ni: int = data["ni"]
    dim = [len(data["k"]), 2 * ni, 3, 4 * ni]
    xy = np.ones(dim[0] + dim[1])
    Ff: List[Any] = [float("nan"), float("nan"), 0]

    return prob_fn, dim, xy, Ff


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def get_problem_info(
    prob_no_name: int | str,
) -> Tuple[Union[str, Callable], List[int], np.ndarray, List[Any]]:
    """Return metadata for a BOLIB bilevel test problem.

    Parameters
    ----------
    prob_no_name : int or str
        Problem identifier — either a numeric index  (1–161) or a
        canonical problem name (e.g. ``'Bard1988Ex1'``).  String names
        containing ``'OptimalControl'`` trigger dynamic module loading.

    Returns
    -------
    probname : str or callable
        Canonical problem name.  For *OptimalControl* problems this is
        a callable wrapping the problem function.
    dim : list of int
        ``[n_x, n_y, n_G, n_g]`` — upper-level variables, lower-level
        variables, upper-level constraints, lower-level constraints.
    xy : ndarray
        Default starting point ``(x₀; y₀)``.
    Ff : list
        ``[F*, f*, status]`` where *status* is 1 (global optimum),
        2 (best known), or 0 (unknown).

    Raises
    ------
    ValueError
        If the problem is not found.
    """
    # --- OptimalControl: handled dynamically ----------------------------
    if isinstance(prob_no_name, str) and "OptimalControl" in prob_no_name:
        prob_fn, dim, xy, Ff = _load_optimal_control(prob_no_name)
        return prob_fn, dim, xy, Ff

    # --- Static catalogue -----------------------------------------------
    name = _resolve_name(prob_no_name)
    if _CATALOGUE is None:
        _load_catalogue()
    assert _CATALOGUE is not None
    entry = _CATALOGUE[name]

    dim = list(entry["dim"])
    xy = np.asarray(entry["xy"], dtype=float)
    Ff = [
        float("nan") if v is None else v
        for v in entry["Ff"]
    ]

    return name, dim, xy, Ff
