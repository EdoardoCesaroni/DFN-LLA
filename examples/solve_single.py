#!/usr/bin/env python3
"""Solve a single BOLIB bilevel problem with DFN-LLA.

Usage
-----
    python examples/solve_single.py BardBook1998
    python examples/solve_single.py --method SLSQP --zeta-bar 1e-9 BardBook1998
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys

import numpy as np

# Allow running from the repo root without installing the package
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dfn_lla import BilevelConfig, BilevelOptimizer, get_problem_info
from dfn_lla.utils import symbolic_constraint_analysis, tighten_x_bounds


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _load_problem(name: str):
    """Search ``test_problems/`` recursively for *<name>.py* and load it."""
    base = os.path.join(os.path.dirname(__file__), "..", "test_problems")
    for root, _dirs, files in os.walk(base):
        if f"{name}.py" in files:
            path = os.path.join(root, f"{name}.py")
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return getattr(mod, name), root
    raise FileNotFoundError(f"Problem '{name}' not found under test_problems/")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Solve a BOLIB problem with DFN-LLA")
    ap.add_argument("problem", help="Problem name (e.g. BardBook1998)")
    ap.add_argument("--method", default="uno",
                    choices=["uno", "SLSQP", "trust-constr", "knitro"])
    ap.add_argument("--zeta-bar", type=float, default=1e-6)
    ap.add_argument("--max-evals", type=int, default=2000)
    ap.add_argument("--verbosity", type=int, default=2)
    ap.add_argument("--no-ms", action="store_true", help="Disable multiple step-sizes")
    ap.add_argument("--no-extrapolation", action="store_true", help="NL mode (no extrapolation)")
    ap.add_argument("--fixed-ll-tol", action="store_true", help="LLF mode (fixed lower-level tolerance)")
    args = ap.parse_args()

    prob_fun, folder = _load_problem(args.problem)
    _, dims, xy0, Ff = get_problem_info(args.problem)
    dim_x, dim_y = dims[0], dims[1]

    # Detect whether this is a "General" or "OptimalControl" problem
    general = any(d in folder for d in ("General", "OptimalControl"))

    # Box bounds
    if general:
        box = prob_fun(np.zeros(dim_x), np.zeros(dim_y), "G", keyG="box")
    else:
        box = prob_fun(np.zeros(dim_x), np.zeros(dim_y), "G")

    # Extract tighter bounds and x-only constraints from g
    try:
        x_s, y_s, g_sym = symbolic_constraint_analysis(prob_fun, dim_x, dim_y)
        bounds, g_index = tighten_x_bounds(g_sym, x_s, y_s, np.copy(box))
    except Exception:
        bounds = np.copy(box)
        g_index = np.array([], dtype=int)

    bl, bu = bounds[:, 0], bounds[:, 1]

    # Starting point
    x0 = np.array(xy0[:dim_x], dtype=np.double)
    y0 = np.array(xy0[dim_x:], dtype=np.double)

    is_nonconvex = "NonConvex" in folder
    ll_multistart = 50 if is_nonconvex else 1

    cfg = BilevelConfig(
        zeta_bar=args.zeta_bar,
        general=general,
        verbosity=args.verbosity,
        ll_multistart=ll_multistart,
        n_upper_eval_max=args.max_evals,
        MS=not args.no_ms,
        NL=args.no_extrapolation,
        LLF=args.fixed_ll_tol,
        method=args.method,
    )

    opt = BilevelOptimizer(prob_fun, bl, bu, cfg, g_index)
    result = opt.solve(x0.copy(), y0=y0)

    # ---- Output ----
    print("\n" + "=" * 60)
    print(f"  Problem  : {args.problem}")
    print(f"  Setting  : {cfg.setting}")
    print(f"  Method   : {cfg.method}")
    print(f"  Stop     : {result.stop_flag}")
    print(f"  f(x,y)   : {float(result.f):.6e}")
    print(f"  f0       : {float(result.f0):.6e}")
    x = np.asarray(result.x)
    y = np.asarray(result.y) if result.y is not None else None
    print(f"  x*       : {np.array2string(x, precision=6, separator=', ')}")
    if y is not None:
        print(f"  y*       : {np.array2string(y, precision=6, separator=', ')}")
    print(f"  KKT      : {result.kkt_resume:.2e}")
    print(f"  nF_upper : {result.state.n_upper_evals}")
    print(f"  nf_lower : {result.state.n_lower_evals}")
    print("=" * 60)

    # Compare with best known
    status_map = {0: "Unknown", 1: "Global optimum", 2: "Best known"}
    print(f"\n  Best known ({status_map.get(Ff[2], 'Unknown')}):")
    print(f"    F* = {Ff[0]},  f* = {Ff[1]}")
    if y is not None:
        F_out = float(prob_fun(x.flatten(), y.flatten(), "F"))
        f_out = float(prob_fun(x.flatten(), y.flatten(), "f"))
        print(f"  Computed: F = {F_out:.6e},  f = {f_out:.6e}")


if __name__ == "__main__":
    main()
