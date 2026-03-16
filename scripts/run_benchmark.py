#!/usr/bin/env python3
"""Run DFN-LLA on all BOLIB benchmark problems.

Produces an Excel summary file per top-level folder and optional
per-problem CSV iteration logs.

Usage
-----
    # Default: MS-DFN-LLA with uno solver, ζ̄ = 1e-6
    python scripts/run_benchmark.py

    # Custom
    python scripts/run_benchmark.py --zeta-bar 1e-9 --method SLSQP --no-ms

    # Specific problem folders
    python scripts/run_benchmark.py --folders Box Unconstrained

    # Save per-problem CSV iteration logs
    python scripts/run_benchmark.py --save-csv
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import warnings

import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from tqdm import tqdm

# Allow running from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dfn_lla import BilevelConfig, BilevelOptimizer, get_problem_info
from dfn_lla.utils import symbolic_constraint_analysis, tighten_x_bounds

warnings.filterwarnings(
    "ignore",
    message="Conversion of an array with ndim > 0 to a scalar is deprecated",
)

PROBLEMS_ROOT = os.path.join(os.path.dirname(__file__), "..", "test_problems")

# Sub-folder names that contain non-convex problems → multistart LL
_NONCONVEX_FOLDERS = {"NonConvex"}

# Top-level folders where problems have general upper-level constraints
_GENERAL_FOLDERS = {"General", "OptimalControl"}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def load_problem_function(file_path: str):
    """Dynamically load a BOLIB problem module."""
    name = os.path.splitext(os.path.basename(file_path))[0]
    spec = importlib.util.spec_from_file_location(name, file_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return getattr(mod, name)


def evaluate_constraints(prob_fun, x, y, general):
    """Return (max upper-level violation, max lower-level violation)."""
    if general:
        G = prob_fun(x, y, "G", keyG="general").flatten()
    else:
        G = np.array(0.0)
    g = prob_fun(x, y, "g").flatten()
    max_G = max(float(np.max(G)), 0.0) if np.asarray(G).size > 0 else 0.0
    max_g = max(float(np.max(g)), 0.0) if g.size > 0 else 0.0
    return max_G, max_g


# ------------------------------------------------------------------
# Per-folder runner
# ------------------------------------------------------------------

def process_folder(
    folder: str,
    *,
    zeta_bar: float,
    method: str,
    ms: bool,
    nl: bool,
    llf: bool,
    n_upper_eval_max: int,
    verbosity: int,
    multistart_upper: int,
    multistart_lower_nonconvex: int,
    save_csv: bool,
    parallel: bool = False,
):
    """Process all sub-folders under *folder* and write an Excel summary."""

    # In parallel mode, redirect stdout/stderr to a per-folder log file
    _orig_stdout = _orig_stderr = None
    log_fh = None
    if parallel:
        log_path = os.path.join(os.path.dirname(__file__) or ".",
                                f"log_{folder}.out")
        log_fh = open(log_path, "w")
        _orig_stdout, _orig_stderr = sys.stdout, sys.stderr
        sys.stdout = sys.stderr = log_fh

    try:
        _process_folder_impl(
            folder, zeta_bar=zeta_bar, method=method, ms=ms, nl=nl,
            llf=llf, n_upper_eval_max=n_upper_eval_max,
            verbosity=verbosity, multistart_upper=multistart_upper,
            multistart_lower_nonconvex=multistart_lower_nonconvex,
            save_csv=save_csv,
        )
    finally:
        if _orig_stdout is not None:
            log_fh.close()
            sys.stdout, sys.stderr = _orig_stdout, _orig_stderr


def _process_folder_impl(
    folder: str,
    *,
    zeta_bar: float,
    method: str,
    ms: bool,
    nl: bool,
    llf: bool,
    n_upper_eval_max: int,
    verbosity: int,
    multistart_upper: int,
    multistart_lower_nonconvex: int,
    save_csv: bool,
):

    """Process all problems in *folder* (inner implementation)."""

    general = folder in _GENERAL_FOLDERS

    # DataFrame columns
    cols = ["Problem", "Category", "FeasX0"]
    if general:
        cols.append("UpperViol")
    cols += ["F_out", "F_known", "f_out", "f_known",
             "Status", "KKT", "nF", "nf", "StopReason"]

    rows: list[list] = []

    folder_path = os.path.join(PROBLEMS_ROOT, folder)
    if not os.path.isdir(folder_path):
        print(f"[WARN] Folder not found: {folder_path}")
        return

    for sub_name in tqdm(sorted(os.listdir(folder_path)), desc=folder):
        sub_path = os.path.join(folder_path, sub_name)
        if not os.path.isdir(sub_path):
            continue

        ll_multistart = multistart_lower_nonconvex if sub_name in _NONCONVEX_FOLDERS else 1

        py_files = sorted(
            f for f in os.listdir(sub_path)
            if f.endswith(".py") and not f.startswith("_")
        )

        for filename in tqdm(py_files, desc=sub_name, leave=False):
            problem_name = os.path.splitext(filename)[0]
            if problem_name == "OptimalControl":
                continue
          

            file_path = os.path.join(sub_path, filename)
            prob_fun = load_problem_function(file_path)
            print(problem_name)
            _, dims, xy0, Ff = get_problem_info(problem_name)
            dim_x, dim_y = dims[0], dims[1]

            # Box bounds
            if general:
                box = prob_fun(np.zeros(dim_x), np.zeros(dim_y),
                               "G", keyG="box")
            else:
                box = prob_fun(np.zeros(dim_x), np.zeros(dim_y), "G")

            # Symbolic constraint extraction
            try:
                x_s, y_s, g_sym = symbolic_constraint_analysis(
                    prob_fun, dim_x, dim_y)
                bounds, g_index = tighten_x_bounds(
                    g_sym, x_s, y_s, np.copy(box))
                bl, bu = bounds[:, 0], bounds[:, 1]
            except Exception:
                bounds = np.copy(box)
                bl, bu = box[:, 0], box[:, 1]
                g_index = np.array([], dtype=int)

            # Pre-create per-folder CSV directory once
            csv_dir = os.path.join(
                os.path.dirname(__file__) or ".",
                f"csv_{folder}_{multistart_upper}",
            )
            if save_csv:
                os.makedirs(csv_dir, exist_ok=True)

            for seed in range(1, multistart_upper + 1):
                rng = np.random.default_rng(seed)


                # --- Starting point ---
                if multistart_upper > 1:
                    if np.all(np.abs(xy0[:dim_x]) < 1e-8):
                        f_bl = np.where(np.isfinite(bl), bl, -1e2)
                        f_bu = np.where(np.isfinite(bu), bu, 1e2)
                    else:
                        f_bl = np.where(np.isfinite(bl), bl,
                                        -10 * np.abs(np.max(xy0[:dim_x])))
                        f_bu = np.where(np.isfinite(bu), bu,
                                        10 * np.abs(np.max(xy0[:dim_x])))
                    x0 = rng.uniform(f_bl, f_bu, dim_x)
                    y0 = None
                    feas_flag = True
                else:
                    x0 = np.array(xy0[:dim_x], dtype=np.double)
                    y0 = np.array(xy0[dim_x:], dtype=np.double)
                    if np.any((x0 < bl) | (x0 > bu)):
                        feas_flag = False
                        f_bl = np.where(np.isfinite(bl), bl, -1e2)
                        f_bu = np.where(np.isfinite(bu), bu, 1e2)
                        for i in np.where((x0 < bl) | (x0 > bu))[0]:
                            x0[i] = rng.uniform(f_bl[i], f_bu[i])
                    else:
                        feas_flag = True

                # --- Solve ---
                if save_csv:
                    csv_suffix = "" if seed == 1 else f"_{seed}"
                    logfile_path = os.path.join(
                        csv_dir, f"{problem_name}{csv_suffix}")
                else:
                    logfile_path = False

                cfg = BilevelConfig(
                    zeta_bar=zeta_bar,
                    general=general, verbosity=verbosity,
                    logfile=logfile_path, ll_multistart=ll_multistart,
                    n_upper_eval_max=n_upper_eval_max,
                    MS=ms, LLF=llf, NL=nl, method=method,
                )

                opt = BilevelOptimizer(prob_fun, bl, bu, cfg, g_index)
                result = opt.solve(np.copy(x0).flatten(), y0=y0)

                x = np.asarray(result.x)
                y = (np.asarray(result.y)
                     if result.y is not None else None)

                # --- Evaluate final objectives ---
                max_G, max_g = 0.0, 0.0
                if y is not None:
                    F_out = float(prob_fun(x.flatten(), y.flatten(), "F"))
                    f_out = float(prob_fun(x.flatten(), y.flatten(), "f"))
                    max_G, max_g = evaluate_constraints(
                        prob_fun, x, y, general)
                else:
                    F_out, f_out = np.nan, np.nan

                # --- Append to DataFrame ---
                status_map = {0: "Unknown", 1: "Global optimum",
                              2: "Best known"}
                status = status_map.get(Ff[2], "Unknown")

                row = [problem_name, sub_name, feas_flag]
                if general:
                    row.append(max_G)
                row += [
                    F_out, Ff[0], f_out, Ff[1], status,
                    result.kkt_resume,
                    result.state.n_upper_evals,
                    result.state.n_lower_evals,
                    result.stop_flag,
                ]
                rows.append(row)

    # --- Write Excel summary ---
    df = pd.DataFrame(rows, columns=cols)
    out_name = f"results_{folder}.xlsx"
    df.to_excel(out_name, index=False)
    print(f"\n  Results saved to {out_name}  ({len(df)} rows)")


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="Run DFN-LLA on BOLIB benchmarks")
    ap.add_argument(
        "--folders", nargs="+",
        default=["Box", "Unconstrained", "General"],
        help="Top-level problem folders to process")
    
    ap.add_argument("--zeta-bar", type=float, default=1e-6)
    ap.add_argument("--method", default="uno",
                    choices=["uno", "SLSQP", "trust-constr", "knitro"])
    
    ap.add_argument("--max-evals", type=int, default=1500)
    ap.add_argument("--verbosity", type=int, default=2)
    ap.add_argument("--multistart-upper", type=int, default=1)
    ap.add_argument("--multistart-lower-nonconvex", type=int, default=50)

    ap.add_argument("--no-ms", action="store_true")
    ap.add_argument("--no-extrapolation", action="store_true")
    ap.add_argument("--fixed-ll-tol", action="store_true")

    ap.add_argument("--save-csv", action="store_true",
                    help="Save per-problem CSV iteration logs")
    ap.add_argument("--parallel", action="store_true",
                    help="Run folders in parallel via ProcessPoolExecutor")
    args = ap.parse_args()

    common = dict(
        zeta_bar=args.zeta_bar, method=args.method,
        ms=not args.no_ms, nl=args.no_extrapolation,
        llf=args.fixed_ll_tol, n_upper_eval_max=args.max_evals,
        verbosity=args.verbosity, multistart_upper=args.multistart_upper,
        save_csv=args.save_csv,
        multistart_lower_nonconvex=args.multistart_lower_nonconvex,
        parallel=args.parallel,
    )

    if args.parallel:
        with ProcessPoolExecutor() as ex:
            futs = [ex.submit(process_folder, f, **common)
                    for f in args.folders]
            for fut in as_completed(futs):
                fut.result()
    else:
        for folder in args.folders:
            process_folder(folder, **common)


if __name__ == "__main__":
    main()
