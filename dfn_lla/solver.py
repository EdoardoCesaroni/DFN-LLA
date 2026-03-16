"""DFN-LLA bilevel optimizer: upper-level direct-search with adaptive
lower-level accuracy.

This module implements the derivative-free bilevel optimization algorithm
described in:

    E. Cesaroni, G. Liuzzi, S. Lucidi,
    "Derivative-Free Bilevel Optimization with Inexact Lower-Level Solutions",

The upper-level search combines coordinate linesearch along axis-aligned
directions with projected linesearch along dense (Sobol / Halton) directions.
The lower-level problem is solved at each trial point with a tolerance
that is progressively refined.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Dict, Tuple

import numpy as np
from scipy.stats.qmc import Halton
import sobol_seq

from .config import BilevelConfig, LowerLevelResult, OptimizationResult, SolverState
from .logger import PerformanceLogger
from .lower_level import LowerLevelSolver
from .utils import gen_base, gram_schmidt, stopping_reason

log = logging.getLogger("dfn_lla.solver")


# ======================================================================
# Evaluation cache
# ======================================================================

class _Cache:
    """Simple evaluation cache keyed on ``(x, y)``.

    Caching behaviour depends on ``y0_strategy``:

    * ``'random'`` — cache is **skipped** (the starting point changes
      at every call, so a hit would be stale).
    * ``'zeros'`` / ``'ones'`` — the LL start is deterministic and
      does not depend on *y*, so the key is **x only**.
    * ``'previous'`` — the LL start *is* the previous *y*, so the
      key is ``(x, y)``.
    """

    def __init__(self, y0_strategy: str, verbosity: int = 0) -> None:
        self._data: Dict[bytes, Tuple[float, Dict[str, Any]]] = {}
        self._verbosity = verbosity
        self._strategy = y0_strategy

    def lookup(
        self,
        x: np.ndarray,
        y: np.ndarray | None,
    ) -> Tuple[float, Dict[str, Any]] | None:
        if self._strategy == "random":
            return None
        key = self._make_key(x, y)
        return self._data.get(key, None)

    def add(
        self,
        x: np.ndarray,
        f_val: float,
        meta: Dict[str, Any],
        y: np.ndarray | None,
    ) -> None:
        if self._strategy == "random":
            return
        self._data[self._make_key(x, y)] = (f_val, meta)
        if self._verbosity >= 4:
            log.debug("  [Cache] %d entries  |  f = %.6e",
                      len(self._data), float(f_val))

    def clear(self) -> None:
        self._data.clear()

    def _make_key(self, x: np.ndarray, y: np.ndarray | None) -> bytes:
        xb = np.asarray(x, dtype=np.double).tobytes()
        if self._strategy in ("zeros", "ones"):
            return xb  # y is irrelevant
        # "previous": include y in the key
        if y is not None:
            return xb + np.asarray(y, dtype=np.double).tobytes()
        return xb


# ======================================================================
# Linesearch routines
# ======================================================================

class _LineSearch:
    """Coordinate and projected linesearch with sufficient-decrease check.

    The sufficient-decrease condition is::

        f(x + alpha d) < f(x) - gamma alpha^2

    followed by an extrapolation phase (unless *NL* mode is active).
    """

    def __init__(
        self,
        cfg: BilevelConfig,
        evaluate_cb: Callable,
        bl: np.ndarray,
        bu: np.ndarray,
    ) -> None:
        self.cfg = cfg
        self.evaluate = evaluate_cb
        self.bl = bl
        self.bu = bu

    # ----- coordinate linesearch (axis-aligned) -------------------------
    def coordinate(
        self,
        x: np.ndarray,
        j: int,
        zeta: float,
        y: np.ndarray | None,
        rho: np.ndarray,
        f: float,
        dj: float,
        step_j: float,
        eval_counts: list,
        alpha_max: float,
    ):
        """Coordinate linesearch along variable *j*.

        Returns ``(alpha, step_j, f_new, dj, y, rho, ll_result)``.
        """
        gamma = np.double(self.cfg.forcing_gamma)
        theta = np.double(self.cfg.theta)
        delta = np.double(self.cfg.delta)
        verb = self.cfg.verbosity

        at_boundary = 0
        reversal_count = 0
        x_j = x[j]
        bl_j = self.bl[j]
        bu_j = self.bu[j]

        # Step too small -> skip
        if np.abs(step_j) <= 1e-3 * np.minimum(1.0, alpha_max):
            if verb >= 1:
                log.info("  [LS coord] Step too small: step=%.2e, "
                         "alpha_max=%.2e", step_j, alpha_max)
            return 0.0, step_j, f, dj, None, None, None

        for _direction_trial in range(2):
            # Clip step to box boundary
            if dj > 0.0:
                if step_j - (bu_j - x_j) < -1e-6:
                    alpha = np.maximum(1e-24, step_j)
                else:
                    alpha = bu_j - x_j
                    at_boundary = 1
            else:
                if step_j - (x_j - bl_j) < -1e-6:
                    alpha = np.maximum(1e-24, step_j)
                else:
                    alpha = x_j - bl_j
                    at_boundary = 1

            if verb >= 3 and at_boundary:
                log.debug("  [LS coord] At boundary: j=%d, dj=%.5e, "
                          "alpha=%.5e", j, dj, alpha)

            # Step still too small -> reverse direction
            if alpha <= 1e-3 * np.minimum(1.0, alpha_max):
                dj = -dj
                reversal_count += 1
                at_boundary = 0
                if verb >= 3:
                    log.debug("  [LS coord] Reversing direction j=%d, "
                              "dj=%.5e", j, dj)
                alpha = 0.0
            else:
                z = x.copy()
                z[j] = x_j + alpha * dj

                fz, yz, rhoz, res_ll_z, _ = self.evaluate(
                    z, zeta, eval_counts, y=y, rho=rho,
                )

                # Recovery from infinite objective
                if np.isinf(f) and np.isfinite(fz):
                    return alpha, alpha / delta, fz, dj, yz, rhoz, res_ll_z

                if verb >= 3:
                    log.debug("  [LS coord] fz=%.5e, alpha=%.5e",
                              float(fz), alpha)
                    log.debug("  [LS coord] x_z = %s", np.array2string(z, precision=5, separator=", "))

                # Sufficient decrease check
                f_sufficient = f - gamma * alpha**2
                if fz < f_sufficient:

                    if self.cfg.NL:
                        return alpha, alpha / delta, fz, dj, yz, rhoz, res_ll_z

                    # --- Extrapolation phase ---
                    while True:
                        if at_boundary:
                            if verb >= 3:
                                log.debug("  [LS coord] Accepting at "
                                          "boundary: f=%.5e", float(fz))
                            return (alpha, theta * alpha, fz, dj,
                                    yz, rhoz, res_ll_z)

                        # Expand step
                        if dj > 0.0:
                            if alpha / delta - (bu_j - x_j) < -1e-6:
                                alpha_ex = alpha / delta
                            else:
                                alpha_ex = bu_j - x_j
                                at_boundary = 1
                        else:
                            if alpha / delta - (x_j - bl_j) < -1e-6:
                                alpha_ex = alpha / delta
                            else:
                                alpha_ex = x_j - bl_j
                                at_boundary = 1

                        z[j] = x_j + alpha_ex * dj
                        fzd, yd, rhod, res_ll_d, _ = self.evaluate(
                            z, zeta, eval_counts, y=yz, rho=rhoz,
                        )

                        if verb >= 3:
                            log.debug("  [LS coord] Expansion: f=%.5e, "
                                      "alpha_ex=%.5e", float(fzd), alpha_ex)
                            log.debug("  [LS coord] x_ex = %s", np.array2string(z, precision=5, separator=", "))

                        if self.cfg.monotone:
                            f_suff_ex = fz - gamma * alpha_ex**2
                        else:
                            f_suff_ex = f - gamma * alpha_ex**2

                        if fzd < f_suff_ex:
                            fz = fzd
                            alpha = alpha_ex
                            yz = yd
                            rhoz = rhod
                            res_ll_z = res_ll_d
                        else:
                            if verb >= 3:
                                z[j] = x_j + alpha * dj
                                log.debug("  [LS coord] Accepting: f=%.5e",
                                          float(fz))
                                log.debug("  [LS coord] x = %s", np.array2string(z, precision=5, separator=", "))
                                
                            return (alpha, theta * alpha, fz, dj,
                                    yz, rhoz, res_ll_z)
                else:
                    # Reverse direction and try again
                    dj = -dj
                    at_boundary = 0
                    if verb >= 3:
                        log.debug("  [LS coord] No decrease, reversing j=%d",
                                  j)

        # Both directions failed
        if reversal_count != 2:
            step_j = theta * step_j
        return 0.0, step_j, f, dj, None, None, None

    # ----- projected linesearch (dense direction) -----------------------
    def projected(
        self,
        x: np.ndarray,
        zeta: float,
        y: np.ndarray | None,
        rho: np.ndarray,
        f: float,
        d: np.ndarray,
        step_d: float,
        eval_counts: list,
        alpha_max: float,
    ):
        """Projected linesearch along dense direction *d*.

        Returns ``(alpha, step_d, f_new, d, y, rho, ll_result)``.
        """
        gamma = np.double(self.cfg.forcing_gamma)
        theta = np.double(self.cfg.theta)
        delta = np.double(self.cfg.delta)
        bl = self.bl
        bu = self.bu
        verb = self.cfg.verbosity

        if np.abs(step_d) <= 1e-3 * np.minimum(1.0, alpha_max):
            if verb >= 1:
                log.info("  [LS dense] Step too small: step=%.2e", step_d)
            return 0.0, step_d, f, d, None, None, None

        for _direction_trial in range(2):
            alpha = float(step_d)
            z = np.maximum(bl, np.minimum(bu, x + alpha * d))

            fz, yz, rhoz, res_ll_z, _ = self.evaluate(
                z, zeta, eval_counts, y=y, rho=rho,
            )

            if np.isinf(f) and np.isfinite(fz):
                return alpha, alpha / delta, fz, d, yz, rhoz, res_ll_z

            if verb >= 3:
                log.debug("  [LS dense] fz=%.5e, alpha=%.5e",
                          float(fz), alpha)
                log.debug("  [LS dense] x_z = %s", np.array2string(z, precision=5, separator=", "))

            f_sufficient = f - gamma * alpha**2
            if fz < f_sufficient:

                if self.cfg.NL:
                    return alpha, alpha / delta, fz, d, yz, rhoz, res_ll_z

                # --- Extrapolation phase ---
                while True:
                    alpha_ex = alpha / delta

                    z = np.maximum(bl, np.minimum(bu, x + alpha_ex * d))
                    fzd, yd, rhod, res_ll_d, _ = self.evaluate(
                        z, zeta, eval_counts, y=yz, rho=rhoz,
                    )

                    if verb >= 3:
                        log.debug("  [LS dense] Expansion: f=%.5e, "
                                  "alpha_ex=%.5e", float(fzd), alpha_ex)
                        log.debug("  [LS dense] x_ex = %s", np.array2string(z, precision=5, separator=", "))

                    if self.cfg.monotone:
                        f_suff_ex = fz - gamma * alpha_ex**2
                    else:
                        f_suff_ex = f - gamma * alpha_ex**2

                    if fzd < f_suff_ex:
                        fz = fzd
                        alpha = alpha_ex
                        yz = yd
                        rhoz = rhod
                        res_ll_z = res_ll_d
                    else:

                        if verb >= 3:
                            z = np.maximum(bl, np.minimum(bu, x + alpha * d))
                            log.debug("  [LS dense] Accepting: f=%.5e",
                                      float(fz))
                            log.debug("  [LS dense] x = %s", np.array2string(z, precision=5, separator=", "))
                            
                        if not self.cfg.MS:
                            step_d = alpha
                        else:
                            step_d = theta * alpha
                        return alpha, step_d, fz, d, yz, rhoz, res_ll_z
            else:
                d = -d
                if verb >= 3:
                    log.debug("  [LS dense] No decrease, reversing direction")

        step_d = theta * step_d
        if verb >= 3:
            log.debug("  [LS dense] Both directions failed")
        return 0.0, step_d, f, d, None, None, None


# ======================================================================
# Main bilevel optimizer
# ======================================================================

class BilevelOptimizer:
    """Derivative-free bilevel optimizer (DFN-LLA).

    Parameters
    ----------
    prob_fun : callable
        Problem function with the BOLIB signature
        ``prob_fun(x, y, keyf, ...)``.
    bl, bu : ndarray
        Lower and upper bounds on the upper-level variables *x*.
    config : BilevelConfig
        Algorithmic configuration.
    g_index : ndarray, optional
        Indices of lower-level constraints that depend only on *x*
        (promoted to upper-level constraints).

    Example
    -------
    >>> from dfn_lla import BilevelConfig, BilevelOptimizer
    >>> cfg = BilevelConfig(zeta_bar=1e-6, method="uno")
    >>> opt = BilevelOptimizer(prob_fun, bl, bu, cfg)
    >>> result = opt.solve(x0)
    >>> print(result.f, result.x)
    """

    def __init__(
        self,
        prob_fun: Callable,
        bl: np.ndarray,
        bu: np.ndarray,
        config: BilevelConfig,
        g_index: np.ndarray = np.array([], dtype=int),
    ) -> None:
        self.prob_fun = prob_fun
        self.cfg = config

        # Automatically configure logging from verbosity if no handlers set
        _pkg_logger = logging.getLogger("dfn_lla")
        if not _pkg_logger.handlers:
            from . import configure_logging
            configure_logging(config.verbosity)

        self.logger = PerformanceLogger(prob_fun.__name__, config.logfile)
        self.lower_solver = LowerLevelSolver(prob_fun, config, self.logger)

        self.cache = (
            _Cache(config.y0_strategy, config.verbosity)
            if config.enable_cache else None
        )

        self.bl = bl
        self.bu = bu
        self.g_index = g_index

        self.linesearch = _LineSearch(config, self._evaluate, bl, bu)
        self._start_times: tuple = (0.0, 0.0)
        self.alfa_max = 1.0

    # ------------------------------------------------------------------
    # Step-size initialisation
    # ------------------------------------------------------------------

    def _init_step_sizes(self, n: int, zeta: float) -> np.ndarray:
        """Initialise step sizes: alpha_0 >= zeta_0^{1/3}."""
        alpha_0 = np.maximum(1.0, zeta ** (1.0 / 3.0))
        if not self.cfg.MS:
            return np.array([alpha_0], dtype=np.double)
        return np.full(n, alpha_0, dtype=np.double)

    # ------------------------------------------------------------------
    # Upper-level evaluation (calls lower-level solver)
    # ------------------------------------------------------------------

    def _evaluate(
        self,
        x: np.ndarray,
        zeta: float,
        eval_counts: list,
        y: np.ndarray | None,
        rho: np.ndarray,
    ):
        """Evaluate the penalised upper-level objective at *x*.

        Parameters
        ----------
        y : ndarray or None
            Previous lower-level solution.  The lower-level solver
            combines this with ``cfg.y0_strategy`` to decide the
            actual starting point.

        Returns ``(f_val, y, rho, ll_result, cache_hit)``.
        """
        if self.cache is not None:
            hit = self.cache.lookup(x, y)
            if hit is not None:
                f_cached, meta = hit
                return (
                    f_cached,
                    meta.get("y"),
                    meta.get("rho"),
                    meta.get("ll_res"),
                    True,
                )

        ll_res: LowerLevelResult = self.lower_solver.solve(
            x=x, zeta=zeta, y=y,
            g_index=self.g_index,
            start_times=self._start_times,
            eval_counts=eval_counts, rho=rho, alfa_max=self.alfa_max,
        )

        eval_counts[0] += 1
        f_val = ll_res.penalty_value

        if self.cache is not None:
            self.cache.add(
                x, f_val,
                {"y": ll_res.y, "rho": ll_res.rho, "ll_res": ll_res},
                y,
            )

        return f_val, ll_res.y, ll_res.rho, ll_res, False

    # ------------------------------------------------------------------
    # Iteration helpers
    # ------------------------------------------------------------------

    def _run_coordinate_search(
        self, x, dir_index, d, step_sizes, zeta, y, rho, f, ll_res,
        eval_counts, alpha_max, tol_stop,
    ):
        """Execute one coordinate linesearch step.

        Returns ``(x, f, y, rho, ll_res, step_sizes, zeta, success)``.
        """
        cfg = self.cfg
        step_input = step_sizes[0] if not cfg.MS else step_sizes[dir_index]

        if cfg.verbosity >= 3:
            log.debug("    Coordinate search: j=%d, dj=%.5e, step=%.5e",
                      dir_index, d[dir_index], step_input)

        alpha, step_new, f_new, d[dir_index], t1, t2, t3 = \
            self.linesearch.coordinate(
                x=x, j=dir_index, zeta=zeta,
                y=y, rho=rho, f=f,
                dj=float(d[dir_index]),
                step_j=float(step_input),
                eval_counts=eval_counts, alpha_max=alpha_max,
            )

        if alpha >= tol_stop:
            x[dir_index] += alpha * d[dir_index]
            if not cfg.MS:
                step_sizes[0] = step_new
            else:
                step_sizes[dir_index] = step_new
            f = f_new
            y = t1
            rho = t2
            ll_res = t3
            if cfg.verbosity >= 2:
                log.debug("    -> Coordinate search: SUCCESS")
            return x, f, y, rho, ll_res, step_sizes, zeta, True
        else:
            ma = np.maximum(step_new, tol_stop)
            if not cfg.MS:
                step_sizes[0] = ma
            else:
                step_sizes[dir_index] = ma
            if cfg.verbosity >= 2:
                log.debug("    -> Coordinate search: FAIL (step=%.2e)", ma)

            # Zeta update rule: alpha^3 < zeta and zeta > zeta_bar
            zeta, y, f, rho, ll_res = self._try_zeta_update(
                ma, zeta, x, y, rho, eval_counts,
            )
            return x, f, y, rho, ll_res, step_sizes, zeta, False

    def _run_dense_search(
        self, x, dir_index, d, step_sizes, zeta, y, rho, f, ll_res,
        eval_counts, alpha_max, tol_stop,
    ):
        """Execute one projected linesearch step along a dense direction.

        Returns ``(x, f, y, rho, ll_res, step_sizes, d, zeta, success)``.
        """
        cfg = self.cfg
        step_input = step_sizes[0] if not cfg.MS else step_sizes[dir_index]

        alpha, step_new, f_new, d, t1, t2, t3 = \
            self.linesearch.projected(
                x=x, zeta=zeta, y=y, rho=rho,
                f=f, d=d, step_d=float(step_input),
                eval_counts=eval_counts, alpha_max=alpha_max,
            )

        if alpha >= tol_stop:
            x = np.maximum(self.bl, np.minimum(self.bu, x + alpha * d))
            if not cfg.MS:
                step_sizes[0] = step_new
            else:
                step_sizes[dir_index] = step_new
            f = f_new
            y = t1
            rho = t2
            ll_res = t3
            if cfg.verbosity >= 2:
                log.debug("    -> Projected search: SUCCESS")
            return x, f, y, rho, ll_res, step_sizes, d, zeta, True
        else:
            ma = np.maximum(step_new, tol_stop)
            if not cfg.MS:
                step_sizes[0] = ma
            else:
                step_sizes[dir_index] = ma
            if cfg.verbosity >= 2:
                log.debug("    -> Projected search: FAIL (step=%.2e)", ma)

            zeta, y, f, rho, ll_res = self._try_zeta_update(
                ma, zeta, x, y, rho, eval_counts,
            )
            
            return x, f, y, rho, ll_res, step_sizes, d, zeta, False

    def _try_zeta_update(self, step, zeta, x, y, rho, eval_counts):
        """Apply the zeta-update rule if conditions are met.

        Returns ``(zeta, y, f, rho, ll_res)`` — if no update is needed
        the current ``f`` and ``ll_res`` are not recomputed, and the
        returned ``f`` / ``ll_res`` are ``None`` sentinel values that
        the caller must handle.
        """
        cfg = self.cfg
        if (step**3 < zeta) and (zeta > cfg.zeta_bar):
            zeta = np.maximum(
                cfg.zeta_bar,
                np.minimum(cfg.theta_1 * zeta, step**3),
            )
            if cfg.verbosity >= 1:
                log.info("    ** Zeta updated: %.2e", zeta)

            if self.cache is not None:
                self.cache.clear()

            f, y, rho, ll_res, _ = self._evaluate(
                x, zeta, eval_counts, y=y, rho=rho,
            )
            return zeta, y, f, rho, ll_res

        # No update — return sentinels
        return zeta, y, None, rho, None

    def _update_penalty(
        self, x, y, rho, step_sizes, zeta, eval_counts,
    ):
        """Update the upper-level exact-penalty parameter *rho*.

        Returns ``(f, y, rho, ll_res, step_sizes, viol)`` if a penalty
        update was triggered, otherwise ``(None, y, rho, None, step_sizes, viol)``.
        """
        cfg = self.cfg
        viol = 0.0

        constr = np.array([])
        if cfg.general:
            constr = self.prob_fun(
                x=x.flatten(), y=np.array(y).flatten(),
                keyf="G", keyG="general",
            ).flatten()
        if len(self.g_index) > 0:
            constr = np.append(
                constr,
                self.prob_fun(
                    x=x.flatten(), y=np.array(y).flatten(), keyf="g",
                ).flatten()[self.g_index],
            )

        if constr.size > 0:
            viol = float(np.maximum(0.0, np.max(constr)))
            violating = rho * constr > np.max(step_sizes)

            if np.any(violating):
                if cfg.verbosity >= 1:
                    log.info("    ** Penalty update: shrinking rho")
                    log.info("       Old rho: %s",
                             np.array2string(rho[violating], precision=3))
                rho[violating] *= cfg.rho_shrink_factor
                if cfg.verbosity >= 1:
                    log.info("       New rho: %s",
                             np.array2string(rho[violating], precision=3))
                    log.info("       Upper violation: %.2e", viol)

                if self.cache is not None:
                    self.cache.clear()

                f, y, rho, ll_res, _ = self._evaluate(
                    x, zeta, eval_counts, y=y, rho=rho,
                )
                step_sizes *= 10.0

                if cfg.verbosity >= 1:
                    log.info("       Step sizes scaled x10, "
                             "nF=%d, nf=%d", eval_counts[0], eval_counts[1])
                return f, y, rho, ll_res, step_sizes, viol

        return None, y, rho, None, step_sizes, viol

    # ------------------------------------------------------------------
    # Main optimisation loop
    # ------------------------------------------------------------------

    def solve(
        self,
        x: np.ndarray,
        y0: np.ndarray | None = None,
    ) -> OptimizationResult:
        """Run the bilevel optimisation starting from *x*.

        Parameters
        ----------
        x : ndarray
            Initial upper-level point (must satisfy bound constraints).
        y0 : ndarray, optional
            Explicit initial lower-level guess.  When provided this
            overrides the first-iteration behaviour of
            ``y0_strategy='previous'`` (which would default to a
            random point).  Has no effect when ``y0_strategy`` is
            ``'random'``, ``'zeros'``, or ``'ones'``.

        Returns
        -------
        OptimizationResult
            Contains the best solution found, objective values, and
            diagnostics.
        """
        cfg = self.cfg

        if np.any((x < self.bl) | (x > self.bu)):
            return OptimizationResult(
                x=x, y=None, f=np.inf, f0=np.inf,
                stop_flag="Starting point violates bound constraints",
                kkt_resume=np.inf, state=SolverState(),
            )

        n = len(x)
        zeta = cfg.zeta_0
        step_sizes = self._init_step_sizes(n, zeta)
        tol_stop = cfg.alpha_min()

        eval_counts = [0, 0]   # [n_upper_evals, n_lower_evals]
        state = SolverState(iteration=0, zeta=zeta)
        self._start_times = (time.perf_counter(), time.process_time())

        if cfg.LLF:
            zeta = cfg.zeta_bar

        # ---- Initial evaluation ---------------------------------------
        f, y, rho, ll_res, _ = self._evaluate(
            x, zeta, eval_counts, y=y0, rho=None,
        )
        f0 = float(f)

        state.n_upper_evals = eval_counts[0]
        state.n_lower_evals = eval_counts[1]
        state.zeta = zeta
        state.objective_value = float(f)

        if cfg.verbosity >= 1:
            log.info("")
            log.info("=" * 60)
            log.info(" DFN-LLA Bilevel Optimizer")
            log.info("=" * 60)
            log.info("  Setting       : %s", cfg.setting)
            log.info("  LL solver     : %s", cfg.method)
            log.info("  Initial f     : %.6e", float(f0))
            log.info("  x0            : %s",
                     np.array2string(x, precision=6, separator=", "))
            if isinstance(y, np.ndarray):
                log.info("  y0            : %s",
                         np.array2string(y, precision=6, separator=", "))
            log.info("  zeta_0        : %.2e", zeta)
            log.info("  alpha_min     : %.2e", tol_stop)
            log.info("  step_sizes    : %s",
                     np.array2string(step_sizes, precision=6, separator=", "))
            log.info("=" * 60)

        # ---- Dense-direction sequence ---------------------------------
        if n > 1:
            if cfg.sequence_type == 1:
                halton_sampler = Halton(d=n, scramble=False)
                halton_pts = halton_sampler.random(cfg.n_upper_eval_max + 1000)
                halton_index = 1000
                d_dense = np.asarray(halton_pts[halton_index - 1],
                                     dtype=np.double)
            elif cfg.sequence_type == 2:
                sobol_index = 10000
                d_dense, sobol_index = sobol_seq.i4_sobol(n, sobol_index)
            else:
                raise ValueError(f"Invalid sequence_type={cfg.sequence_type}")

        # ---- Direction set --------------------------------------------
        if not cfg.MS and n > 1:
            directions = gram_schmidt(gen_base(d_dense))
            search_type = 1  
        else:
            directions = np.eye(n, dtype=np.double)
            search_type = 0

        dir_index = 0
        dense_threshold = cfg.dense_threshold

        if not cfg.MS:
            dense_threshold = 1e16  #  disable auto-switch
            if n == 1:
                search_type = 0

        viol = getattr(ll_res, "upper_violation", np.inf)

        # ================================================================
        # MAIN LOOP
        # ================================================================
        while True:
            alpha_max = float(np.max(step_sizes))
            state.alpha_max = alpha_max
            self.alfa_max = alpha_max

            # ---- Stopping check ---------------------------------------
            stop_msg = stopping_reason(
                alpha_max, eval_counts, state.iteration, tol_stop,
                cfg.n_upper_eval_max, self._start_times[1],
                cfg.max_iter, cfg.max_cpu_time,
            )
            
            if stop_msg:
                state.stop_flag = stop_msg
                if cfg.verbosity >= 1:
                    log.info("\n%s\n%s\n%s", "*" * 60, stop_msg, "*" * 60)
                break

            # ---- Iteration banner -------------------------------------
            if cfg.verbosity >= 1:
                log.info(
                    "\n  Iter %4d  |  nF=%5d  nf=%5d  |  "
                    "P=%12.5e  |  alpha_max=%10.3e  |  "
                    "zeta=%10.3e  |  viol_upper=%.2e  |  "
                    "KKT=%.2e",
                    state.iteration, eval_counts[0], eval_counts[1],
                    float(f), alpha_max, zeta, viol,
                    ll_res.kkt_resume,
                )
            if cfg.verbosity >= 2:
                log.debug("    x = %s",
                          np.array2string(x, precision=6, separator=", "))
                log.debug("    step_sizes = %s",
                          np.array2string(step_sizes, precision=6,
                                          separator=", "))
                if isinstance(y, np.ndarray):
                    log.debug("    y = %s",
                              np.array2string(y, precision=6, separator=", "))

            d = directions[:, dir_index].copy()

            if cfg.LLF:
                zeta = cfg.zeta_bar

            # ---- Coordinate search (search_type == 0) -----------------
            if search_type == 0:
                (x, f_new, y_new, rho, ll_new,
                 step_sizes, zeta, _ok) = self._run_coordinate_search(
                    x, dir_index, d, step_sizes, zeta, y, rho, f, ll_res,
                    eval_counts, alpha_max, tol_stop,
                )
                if f_new is not None:
                    f = f_new
                if y_new is not None:
                    y = y_new
                if ll_new is not None:
                    ll_res = ll_new

            # ---- Dense / projected search (search_type == 1) ----------
            elif search_type == 1:
                (x, f_new, y_new, rho, ll_new,
                 step_sizes, d, zeta, _ok) = self._run_dense_search(
                    x, dir_index, d, step_sizes, zeta, y, rho, f, ll_res,
                    eval_counts, alpha_max, tol_stop,
                )
                if f_new is not None:
                    f = f_new
                if y_new is not None:
                    y = y_new
                if ll_new is not None:
                    ll_res = ll_new

            # Store updated direction
            directions[:, dir_index] = d

            # ---- Advance direction index ------------------------------
            if dir_index < n - 1:
                dir_index += 1
            else:
                # Full cycle completed — check if dense switch is needed
                if np.max(step_sizes) <= dense_threshold and n > 1:
                    search_type = 1

                    if cfg.sequence_type == 1:
                        halton_index += 2 * n
                        d_dense = np.asarray(
                            halton_pts[halton_index - 1], dtype=np.double
                        )
                    else:
                        d_dense, sobol_index = sobol_seq.i4_sobol(
                            n, sobol_index
                        )

                    directions = gram_schmidt(gen_base(d_dense))

                    if dense_threshold < 1:
                        step_sizes[:] = (cfg.step_reset_factor
                                         * np.mean(step_sizes))
                        dense_threshold *= cfg.threshold_decay

                    if cfg.verbosity >= 2:
                        log.debug("    Dense threshold: %.2e, "
                                  "step reset: %.2e",
                                  dense_threshold, step_sizes[0])

                dir_index = 0

            # ---- Upper-level penalty update ---------------------------
            if rho is not None:
                (f_pen, y, rho, ll_pen,
                 step_sizes, viol) = self._update_penalty(
                    x, y, rho, step_sizes, zeta, eval_counts,
                )
                if f_pen is not None:
                    f = f_pen
                if ll_pen is not None:
                    ll_res = ll_pen

            # ---- State bookkeeping ------------------------------------
            state.iteration += 1
            state.n_upper_evals = eval_counts[0]
            state.n_lower_evals = eval_counts[1]
            state.zeta = float(zeta)
            state.objective_value = float(f)

            if state.iteration % 50 == 0 and cfg.iteration_callback:
                cfg.iteration_callback({
                    "iter": state.iteration, "f": f,
                    "alpha_max": alpha_max, "zeta": zeta,
                })

        # ================================================================
        # END OF MAIN LOOP
        # ================================================================
        state.stop_flag = state.stop_flag or "Finished"
        return OptimizationResult(
            x=x, y=y, f=f, f0=f0,
            stop_flag=state.stop_flag,
            kkt_resume=(ll_res.kkt_resume if ll_res else np.inf),
            state=state,
        )
