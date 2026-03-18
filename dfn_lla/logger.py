"""CSV performance logger for the DFN-LLA solver."""

from __future__ import annotations

import csv
import os
import time
from typing import Sequence

import numpy as np


class PerformanceLogger:
    """Logs per-iteration metrics to a CSV file.

    Each call to :meth:`log_performance` appends one row containing the
    upper-level objective, constraint violation, timing, function evaluation
    counts, KKT metrics, and the active solver/setting labels.

    Parameters
    ----------
    base_name : str
        Base name for the CSV file (typically the problem name).
    enable : bool or str
        ``False`` disables logging.  ``True`` auto-names the file from
        *base_name*.  A string overrides the base name.
    """

    def __init__(self, base_name: str, enable: bool | str) -> None:
        self.base_name = base_name
        self.enabled = bool(enable)
        if not self.enabled:
            self.filename: str | None = None
            return

        # Allow a custom base name via a string
        if isinstance(enable, str) and enable not in ("True", "False"):
            base_name = enable

        base = f"{base_name}.csv"
        if os.path.exists(base):
            counter = 1
            candidate = f"{base_name}_{counter}.csv"
            while os.path.exists(candidate):
                counter += 1
                candidate = f"{base_name}_{counter}.csv"
            self.filename = candidate
        else:
            self.filename = base

    # ------------------------------------------------------------------
    def log_performance(
        self,
        F_upper: float,
        viol_upper: float,
        penalty_parameter: float | np.ndarray | None,
        alfa_max: float,
        start_times: tuple,
        eval_counts: list,
        zeta: float,
        flag: str,
        f_lower: float,
        kkt: Sequence[float],
        method: str,
        status: str | int,
        setting: str,
    ) -> None:
        """Append a single row of performance data to the CSV.

        Parameters
        ----------
        F_upper : float
            Upper-level objective.
        viol_upper : float
            Maximum upper-level constraint violation.
        penalty_parameter : float, ndarray, or None
            Current penalty parameter(s).  When an array, the minimum\n            
            value is logged.  ``None`` is logged as ``None``.
        alfa_max : float
            Current upper-level maximum step size.
        zeta : float
            Current lower-level tolerance.
        start_times : tuple
            ``(wall_start, cpu_start)`` timestamps.
        eval_counts : list
            ``[n_upper_evals, n_lower_evals]``.
        flag : str
            Diagnostic flag from the lower-level solve.
        f_lower : float
            Raw lower-level objective.
        kkt : sequence of float
            ``[stationarity, complementarity, feasibility]`` (may have
            more elements; only the first three are used).
        method : str
            Name of the lower-level solver.
        status : str or int
            Exit status of the lower-level solver.
        setting : str
            Algorithm setting label (e.g. ``"MS-DFN-LLA_no_cache"``).
        """
        if not self.enabled or self.filename is None:
            return

        file_exists = os.path.isfile(self.filename)

        if f_lower == float("inf"):
            F_upper = float("inf")
            kkt = [float("inf")] * 3

        wall_time = time.perf_counter() - start_times[0]
        cpu_time = time.process_time() - start_times[1]

        header = [
            "F_upper",
            "viol_upper",
            "penalty_parameter",
            "alfa_max",
            "LL_tolerance",
            "wall_time",
            "cpu_time",
            "n_upper_eval",
            "n_lower_eval",
            "f_lower",
            "KKT_resume",
            "stationarity",
            "complementarity",
            "viol_lower",
            "method",
            "setting",
            "LL status",
            "flag",
        ]

        try:
            min_rho = float(np.min(penalty_parameter))
        except Exception:
            min_rho = None

        kkt_resume = (
            max(kkt[0], kkt[1], kkt[2])
            if kkt and kkt[1] != float("inf")
            else float("inf")
        )
        
        row = [
            float(F_upper),
            float(viol_upper),
            float(min_rho) if min_rho is not None else "None",
            float(alfa_max),
            float(zeta),
            wall_time,
            cpu_time,
            eval_counts[0],
            eval_counts[1],
            float(f_lower),
            kkt_resume,
            float(kkt[0]),
            float(kkt[1]),
            float(kkt[2]),
            method,
            setting,
            str(status),
            flag,
        ]

        with open(self.filename, mode="a", newline="") as f:
            w = csv.writer(f)
            if not file_exists:
                w.writerow(header)
            w.writerow(row)

    def path(self) -> str | None:
        """Return the path to the CSV file, or ``None`` if logging is off."""
        return self.filename
