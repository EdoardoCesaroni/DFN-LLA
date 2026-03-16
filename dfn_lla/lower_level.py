"""Lower-level solver dispatcher for the DFN-LLA bilevel optimizer.

This module wraps several optimisation back-ends (UNO, SciPy, Knitro)
behind a unified interface.  Each call solves the lower-level problem to
a prescribed tolerance *zeta* and returns a :class:`LowerLevelResult`
that includes the solution, penalised upper-level objective, constraint
violations, and KKT stationarity metrics.
"""

from __future__ import annotations

import gc
import logging
from typing import Callable, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from .config import BilevelConfig, LowerLevelResult
from .logger import PerformanceLogger
from .utils import (
    compute_bound_multipliers_and_grad_L,
    compute_complementarity_metrics,
    estimate_lagrange_multipliers_and_grad_L,
    extract_bounds_from_constraints,
    fd_grad,
    symbolic_problem,
)

log = logging.getLogger("dfn_lla.lower_level")

# ---------------------------------------------------------------------------
# Named constants for numerical thresholds
# ---------------------------------------------------------------------------
EPS_ACTIVE: float = 1e-6
"""Tolerance for detecting active bound constraints."""

FALLBACK_BOUND: float = 1e2
"""Finite bound replacement when true bounds are infinite."""

FD_STEP: float = 1e-8
"""Base finite-difference step size for gradient approximations."""

# ---------------------------------------------------------------------------
# Optional back-ends (gracefully degrade)
# ---------------------------------------------------------------------------
try:
    import unopy  # type: ignore[import-untyped]
    _HAS_UNO = True
except ImportError:
    _HAS_UNO = False

try:
    from knitro.numpy import (  # type: ignore[import-untyped]
        KN_INFINITY,
        KN_OBJGOAL_MINIMIZE,
        KN_PARAM_FEASTOL,
        KN_PARAM_FEASTOLABS,
        KN_PARAM_MAXIT,
        KN_PARAM_OPTTOL,
        KN_PARAM_OPTTOLABS,
        KN_PARAM_OUTLEV,
        KN_RC_EVALFC,
        KN_VARTYPE_CONTINUOUS,
        KN_add_cons,
        KN_add_eval_callback,
        KN_add_vars,
        KN_free,
        KN_get_abs_feas_error,
        KN_get_abs_opt_error,
        KN_get_number_FC_evals,
        KN_get_solution,
        KN_new,
        KN_set_con_lobnds,
        KN_set_con_upbnds,
        KN_set_double_param,
        KN_set_int_param,
        KN_set_obj_goal,
        KN_set_var_lobnds,
        KN_set_var_primal_init_values,
        KN_set_var_types,
        KN_set_var_upbnds,
        KN_solve,
    )
    _HAS_KNITRO = True
except ImportError:
    _HAS_KNITRO = False


class LowerLevelSolver:
    """Solve the lower-level problem for a fixed upper-level point *x*.

    Parameters
    ----------
    prob_fun : callable
        The bilevel problem function (BOLIB signature).
    config : BilevelConfig
        Algorithmic configuration.
    logger : PerformanceLogger
        CSV performance logger.
    """

    def __init__(
        self,
        prob_fun: Callable,
        config: BilevelConfig,
        logger: PerformanceLogger,
    ) -> None:
        self.prob_fun = prob_fun
        self.cfg = config
        self.logger = logger
        self._rng = np.random.default_rng(config.seed)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_functions(
        self, x: np.ndarray, dim_y: int,
    ) -> Tuple[Callable, Callable]:
        """Return ``(f_lower, g_lower)`` closures evaluated at fixed *x*.

        The returned callables accept a single ``y`` argument and
        internally reshape it to ``(dim_y,)`` before calling the
        problem function.
        """

        def f_lower(y: np.ndarray) -> float:
            return self.prob_fun(
                x=x, y=np.asarray(y).reshape(dim_y), keyf="f",
            )

        def g_lower(y: np.ndarray) -> np.ndarray:
            return self.prob_fun(
                x=x, y=np.asarray(y).reshape(dim_y), keyf="g",
            )

        return f_lower, g_lower

    def _extract_bounds(
        self,
        x: np.ndarray,
        dim_y: int,
        g_lower: Callable,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract variable bounds from symbolic constraint analysis.

        Falls back to infinite bounds if the symbolic analysis fails.
        """
        try:
            y_sym, g_sym = symbolic_problem(
                prob_fun=self.prob_fun, x=x, dim_y=dim_y,
            )
            bounds, b_index, x_only_index = extract_bounds_from_constraints(
                g_sym, list(y_sym),
            )
        except Exception:
            is_optimal_control = "OptimalControl" in self.prob_fun.__name__
            if is_optimal_control:
                ni = dim_y // 2
                g_at_zero = g_lower(np.zeros(dim_y))
                ub_y2 = -g_at_zero[0:ni]
                lb_y2 = g_at_zero[ni : 2 * ni]
                bounds = np.hstack((
                    np.full((dim_y, 1), -np.inf),
                    np.full((dim_y, 1), np.inf),
                ))
                bounds[ni : 2 * ni, 0] = lb_y2
                bounds[ni : 2 * ni, 1] = ub_y2
                b_index = np.arange(0, 2 * ni)
                x_only_index = np.array([], dtype=int)
            else:
                if self.cfg.verbosity >= 1:
                    log.info("  [LL] Warning: symbolic bound extraction "
                             "failed; using infinite bounds.")
                bounds = np.hstack((
                    np.full((dim_y, 1), -np.inf),
                    np.full((dim_y, 1), np.inf),
                ))
                b_index = np.array([], dtype=int)
                x_only_index = np.array([], dtype=int)

        return bounds, b_index, x_only_index

    def _generate_y0(
        self,
        y: Optional[np.ndarray],
        dim_y: int,
        lby: np.ndarray,
        uby: np.ndarray,
        seed_offset: int,
    ) -> np.ndarray:
        """Generate an initial point for the lower-level solver.

        The strategy is read from ``self.cfg.y0_strategy``:

        * ``'previous'`` — use *y* if available, else random.
        * ``'random'``   — always generate a uniform-random point.
        * ``'zeros'``    — always ``np.zeros(dim_y)``.
        * ``'ones'``     — always ``np.ones(dim_y)``.

        Parameters
        ----------
        y : ndarray or None
            Previous lower-level solution (used when strategy is
            ``'previous'``).
        dim_y : int
            Lower-level dimension.
        lby, uby : ndarray
            Variable bounds (may contain infinities).
        seed_offset : int
            Added to ``cfg.seed`` for reproducibility.

        Returns
        -------
        ndarray, shape ``(dim_y,)``
        """
        strategy = self.cfg.y0_strategy

        if strategy == "previous" and y is not None:
            return y.copy()

        if strategy == "zeros":
            return np.zeros(dim_y)
        if strategy == "ones":
            return np.ones(dim_y)

        # "random", or "previous" with y=None (first iteration)
        rng = np.random.default_rng(self.cfg.seed + seed_offset)
        finite_lb = np.where(np.isfinite(lby), lby, -FALLBACK_BOUND)
        finite_ub = np.where(np.isfinite(uby), uby, FALLBACK_BOUND)
        y0 = rng.uniform(low=finite_lb, high=finite_ub, size=dim_y)
        if self.cfg.verbosity >= 2:
            log.debug("  [LL] Random y0: %s",
                      np.array2string(y0, precision=6, separator=", "))
        return y0

    # ------------------------------------------------------------------
    # Per-solver back-ends
    # ------------------------------------------------------------------

    def _solve_scipy(
        self, method: str, f_lower: Callable,
        y0: np.ndarray, bounds: np.ndarray, 
        constraints: list, zeta: float, eval_counts: list,
    ) -> Tuple[float, np.ndarray, object]:
        """Solve the lower-level problem with SciPy.

        Parameters
        ----------
        method : str
            SciPy method name (``'trust-constr'`` or ``'SLSQP'``).
        f_lower : callable
            Lower-level objective ``f(y) -> float``.
        y0 : ndarray
            Starting point for *y*.
        bounds : ndarray
            Variable bounds, shape ``(dim_y, 2)``.
        constraints : list
            SciPy inequality constraint dicts.
        zeta : float
            Solver tolerance.
        eval_counts : list
            ``[n_upper_evals, n_lower_evals]`` (``n_lower_evals`` is
            incremented in-place by the number of function evaluations).

        Returns
        -------
        tuple
            ``(objective_value, y_solution, scipy_result_object)``.
        """
        if method == "trust-constr":
            opts = {"maxiter": 10000, "xtol": 1e-15, "gtol": zeta,
                    "barrier_tol": 1e-15}
        else:  # SLSQP
            opts = {"maxiter": 1000, "ftol": zeta}

        res = minimize(
            f_lower, y0.flatten(), method=method,
            constraints=constraints, bounds=bounds, options=opts,
        )

        if (hasattr(res, "status") and res.status == 0
                and method == "trust-constr"):
            if self.cfg.verbosity >= 1:
                log.info("  [LL] trust-constr: max function evaluations "
                         "reached")

        eval_counts[1] += res.nfev
        return res.fun, res.x.flatten(), res

    def _solve_knitro(
        self, f_lower: Callable, g_lower: Callable, y0: np.ndarray,
        bounds: np.ndarray, gen_indices: np.ndarray, dim_y: int,
        zeta: float, eval_counts: list,
    ) -> Tuple[float, np.ndarray, int, np.ndarray, object, int]:
        """Solve the lower-level problem with Artelys Knitro.

        Parameters
        ----------
        f_lower, g_lower : callable
            Lower-level objective and constraint closures.
        y0 : ndarray
            Starting point.
        bounds : ndarray
            Variable bounds, shape ``(dim_y, 2)``.
        gen_indices : ndarray
            Indices of general (non-bound) constraints.
        dim_y : int
            Dimension of the lower-level variable.
        zeta : float
            Solver tolerance.
        eval_counts : list
            Modified in-place.

        Returns
        -------
        tuple
            ``(obj_value, y_solution, status, multipliers, kc_context,
            n_general_constraints)``.

        Raises
        ------
        ImportError
            If Knitro is not installed.
        """
        if not _HAS_KNITRO:
            raise ImportError(
                "Knitro is not installed. Install knitro or "
                "choose a different solver method."
            )

        n_gen = len(gen_indices)

        def callback_eval_fc(kc, cb, evalRequest, evalResult, userParams):
            if evalRequest.type != KN_RC_EVALFC:
                return -1
            x_loc = evalRequest.x
            evalResult.obj = f_lower(x_loc)
            evalResult.c[:] = g_lower(x_loc).reshape(-1)[gen_indices]
            return 0

        lby_kc = np.where(
            np.isinf(bounds[:, 0]), -KN_INFINITY, bounds[:, 0],
        )
        uby_kc = np.where(
            np.isinf(bounds[:, 1]), KN_INFINITY, bounds[:, 1],
        )

        kc = KN_new()
        KN_add_vars(kc, dim_y)
        KN_set_var_lobnds(kc, xLoBnds=lby_kc)
        KN_set_var_upbnds(kc, xUpBnds=uby_kc)
        KN_set_var_types(
            kc, xTypes=[KN_VARTYPE_CONTINUOUS] * dim_y,
        )
        KN_set_var_primal_init_values(kc, xInitVals=y0.flatten())

        KN_add_cons(kc, n_gen)
        KN_set_con_lobnds(
            kc, cLoBnds=np.full(n_gen, -KN_INFINITY),
        )
        KN_set_con_upbnds(kc, cUpBnds=np.zeros(n_gen))
        KN_add_eval_callback(
            kc, evalObj=True, indexCons=range(n_gen),
            funcCallback=callback_eval_fc,
        )
        KN_set_obj_goal(kc, KN_OBJGOAL_MINIMIZE)

        for p, v in [
            (KN_PARAM_FEASTOL, zeta),
            (KN_PARAM_OPTTOL, zeta),
            (KN_PARAM_FEASTOLABS, zeta),
            (KN_PARAM_OPTTOLABS, zeta),
        ]:
            KN_set_double_param(kc, p, v)
        KN_set_int_param(kc, KN_PARAM_MAXIT, 10000)
        KN_set_int_param(kc, KN_PARAM_OUTLEV, 0)

        KN_solve(kc)
        res_status, res_fun, y_res, lam = KN_get_solution(kc)
        eval_counts[1] += KN_get_number_FC_evals(kc)

        if res_status != 0 and self.cfg.verbosity >= 1:
            log.info("  [LL] Knitro exited with status %d", res_status)

        return res_fun, np.asarray(y_res).flatten(), res_status, lam, kc, n_gen

    def _solve_uno(
        self, f_lower: Callable, g_lower: Callable, y0: np.ndarray,
        bounds: np.ndarray, gen_indices: np.ndarray, dim_y: int,
        zeta: float, eval_counts: list,
    ) -> Tuple[float, np.ndarray, int, object, int]:
        """Solve the lower-level problem with UNO (filterSQP).

        Internally provides finite-difference gradients and Jacobians
        to UNO via callback functions.

        Parameters
        ----------
        f_lower, g_lower : callable
            Lower-level objective and constraint closures.
        y0 : ndarray
            Starting point.
        bounds : ndarray
            Variable bounds, shape ``(dim_y, 2)``.
        gen_indices : ndarray
            Indices of general (non-bound) constraints.
        dim_y : int
            Dimension of the lower-level variable.
        zeta : float
            Solver tolerance.
        eval_counts : list
            Modified in-place.

        Returns
        -------
        tuple
            ``(obj_value, y_solution, status, uno_result_object,
            n_general_constraints)``.

        Raises
        ------
        ImportError
            If UNO is not installed.
        """
        if not _HAS_UNO:
            raise ImportError(
                "UNO is not installed. Install unopy or "
                "choose a different solver method."
            )

        lby = bounds[:, 0]
        uby = bounds[:, 1]
        n_constraints = len(gen_indices)

        # ---- UNO callback functions ------------------------------------
        def objective_function(n, y, result, user_data):
            y_arr = np.array(
                [float(y[i]) for i in range(n)], dtype=float,
            )
            result[0] = f_lower(y_arr)
            return 0

        def objective_gradient(n, y, grad, user_data):
            y_arr = np.array(
                [float(y[i]) for i in range(n)], dtype=float,
            )
            g = fd_grad(f_lower, y_arr)
            for i in range(n):
                grad[i] = g[i]
            return 0

        def constraint_functions(n, m, y, result, user_data):
            y_arr = np.array(
                [float(y[i]) for i in range(n)], dtype=float,
            )
            g_sel = g_lower(y_arr)[gen_indices]
            for i in range(len(g_sel)):
                result[i] = g_sel[i]
            return 0

        def constraint_jacobian(n, m, y, jac, user_data):
            y_arr = np.array(
                [float(y[i]) for i in range(n)], dtype=float,
            )
            h = FD_STEP * np.maximum(1.0, np.abs(y_arr))
            g_pert = np.zeros((n, n_constraints))
            for j_idx in range(n):
                yp = y_arr.copy()
                yp[j_idx] += h[j_idx]
                ym = y_arr.copy()
                ym[j_idx] -= h[j_idx]
                g_pert[j_idx, :] = (
                    (g_lower(yp)[gen_indices] - g_lower(ym)[gen_indices])
                    / (2.0 * h[j_idx])
                ).flatten()
            idx = 0
            for i in range(n_constraints):
                for j_idx in range(n):
                    jac[idx] = g_pert[j_idx, i]
                    idx += 1
            return 0

        # ---- Build UNO model ------------------------------------------
        model = unopy.Model("NLP", int(dim_y), lby, uby, 0)
        model.set_objective(
            unopy.MINIMIZE, objective_function, objective_gradient,
        )

        if n_constraints > 0:
            c_lb = np.full(n_constraints, -np.inf)
            c_ub = np.zeros(n_constraints)
            nnz_jac = n_constraints * dim_y
            jac_rows = np.repeat(np.arange(n_constraints), dim_y)
            jac_cols = np.tile(np.arange(dim_y), n_constraints)
            model.set_constraints(
                n_constraints, constraint_functions,
                c_lb, c_ub, nnz_jac, jac_rows, jac_cols,
                constraint_jacobian,
            )

        model.set_initial_primal_iterate(y0.flatten().tolist())

        # ---- Configure UNO solver -------------------------------------
        solver = unopy.UnoSolver()
        solver.set_preset("filtersqp")
        solver.set_option("hessian_model", "zero")

        for opt in [
            "primal_tolerance", "dual_tolerance", "tolerance",
            "stationarity_tolerance", "feasibility_tolerance",
            "complementarity_tolerance", "loose_primal_tolerance",
            "loose_dual_tolerance",
        ]:
            solver.set_option(opt, zeta)

        solver.set_option("residual_norm", "INF")
        solver.set_option("max_iterations", 3000)
        solver.set_option("TR_radius", 10)
        solver.set_option("TR_min_radius", 1e-9)

        if self.cfg.verbosity < 5:
            solver.set_option("logger", "SILENT")

        # ---- Solve ----------------------------------------------------
        res = solver.optimize(model)
        y_res = np.array(
            [float(res.primal_solution[i]) for i in range(dim_y)],
            dtype=float,
        )
        res_fun = f_lower(y_res)
        eval_counts[1] += res.number_objective_evaluations

        feasible_statuses = {
            unopy.SolutionStatus.FEASIBLE_KKT_POINT,
            unopy.SolutionStatus.FEASIBLE_FJ_POINT,
            unopy.SolutionStatus.FEASIBLE_SMALL_STEP,
        }
        if res.solution_status not in feasible_statuses:
            res_status = -1
            if self.cfg.verbosity >= 1:
                log.info("  [LL] UNO status: opt=%s, sol=%s",
                         res.optimization_status, res.solution_status)
        else:
            res_status = 0

        return res_fun, y_res, res_status, res, n_constraints

    # ------------------------------------------------------------------
    # KKT metric extraction (per solver)
    # ------------------------------------------------------------------

    def _extract_kkt_trust_constr(
        self, res, f_lower, g_lower, y_res, lby, uby, gen_indices,
    ):
        """Extract KKT metrics from a ``trust-constr`` result.

        Returns
        -------
        tuple
            ``(lambda_bound, lambda_general, lagrangian_grad, flag)``.
        """
        lam = res.v
        lambda_bound = lam[-1]
        lambda_general = np.array(lam[:-1]).flatten()
        l_grad = res.lagrangian_grad
        return lambda_bound, lambda_general, l_grad, "-"

    def _extract_kkt_slsqp(
        self, res, f_lower, g_lower, y_res, lby, uby, gen_indices,
    ):
        """Extract KKT metrics from an ``SLSQP`` result.

        Falls back to full finite-difference multiplier estimation when
        the SLSQP result indicates all independent variables are fixed.

        Returns
        -------
        tuple
            ``(lambda_bound, lambda_general, lagrangian_grad, flag)``.
        """
        if "All independent variables" in getattr(res, "message", ""):
            lambda_bound, lambda_general, l_grad = \
                estimate_lagrange_multipliers_and_grad_L(
                    f_lower, g_lower, y_res, lby, uby, gen_indices.copy(),
                    eps_act=EPS_ACTIVE,
                )
            lambda_general = -lambda_general
            return lambda_bound, lambda_general, l_grad, "All vars fixed"
        else:
            lambda_general = np.array(res.multipliers).flatten()
            f_grad = res.jac
            lambda_bound, l_grad = compute_bound_multipliers_and_grad_L(
                f_jac=f_grad, g_lower=g_lower, yk=y_res, lby=lby, uby=uby,
                lambda_gen=lambda_general, gen_indices=gen_indices.copy(),
                eps_act=EPS_ACTIVE,
            )
            lambda_general = -lambda_general
            return lambda_bound, lambda_general, l_grad, "-"

    def _extract_kkt_knitro(
        self, lam, kc, f_lower, g_lower, y_res, lby, uby,
        gen_indices, n_gen,
    ):
        """Extract KKT metrics from a Knitro result.

        Also frees the Knitro context ``kc`` and triggers garbage
        collection to release Knitro internal memory.

        Returns
        -------
        tuple
            ``(lambda_bound, lambda_general, lagrangian_grad, flag)``.
        """
        lambda_general = lam[0:n_gen]
        lambda_bound = lam[n_gen:n_gen + len(y_res)]
        lambda_bound, l_grad = compute_bound_multipliers_and_grad_L(
            f_jac=fd_grad(f_lower, y_res), g_lower=g_lower, yk=y_res,
            lby=lby, uby=uby, lambda_gen=lambda_general,
            gen_indices=gen_indices.copy(), lambda_bound=lambda_bound,
            eps_act=EPS_ACTIVE,
        )
        lambda_general = -lambda_general
        opt = np.maximum(
            KN_get_abs_feas_error(kc),
            KN_get_abs_opt_error(kc),
        )
        KN_free(kc)
        gc.collect()  # Knitro may not release all memory without GC
        return lambda_bound, lambda_general, l_grad, "-"

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def solve(
        self,
        x: np.ndarray,
        zeta: float,
        y: Optional[np.ndarray],
        g_index: np.ndarray,
        start_times: tuple,
        eval_counts: list,
        rho: Optional[np.ndarray],
        alfa_max: float,
    ) -> LowerLevelResult:
        """Solve the lower-level problem at upper-level point *x*.

        Parameters
        ----------
        x : ndarray
            Current upper-level solution.
        zeta : float
            Required lower-level tolerance.
        y : ndarray or None
            Previous lower-level solution (used when
            ``cfg.y0_strategy='previous'``).
        g_index : ndarray
            Indices of lower-level constraints that involve only *x*
            (treated as upper-level constraints).
        start_times : tuple
            ``(wall_start, cpu_start)`` for logging.
        eval_counts : list
            ``[n_upper_evals, n_lower_evals]`` (modified in-place).
        rho : ndarray or None
            Current upper-level penalty parameters.
        alfa_max : float
            Current upper-level maximum step size.
        Returns
        -------
        LowerLevelResult
        """
        dim_y: int | None = None

        try:
            y_probe = y if isinstance(y, np.ndarray) else np.zeros(1)
            _dims = self.prob_fun(x, y_probe, "dim")
            if _dims is not None and hasattr(_dims, "__len__"):
                dim_y = int(_dims[1])
            elif _dims is not None:
                dim_y = int(_dims)
        except Exception:
            pass

        # 2. Fall back to the shape of y (if an array).
        if dim_y is None and isinstance(y, np.ndarray):
            dim_y = int(y.size)

        if dim_y is None:
            raise RuntimeError(
                "Cannot determine dim_y: the problem function does not "
                "support keyf='dim' and no previous y is available. "
                "Implement keyf='dim' in your problem function."
            )

        f_lower, g_lower = self._build_functions(x, dim_y)

        # dim_g is the number of lower-level constraints
        _g0 = np.atleast_1d(g_lower(np.zeros(dim_y)))
        dim_g = _g0.shape[0]

        # ---- Extract bounds from symbolic analysis --------------------
        bounds, b_index, x_only_index = self._extract_bounds(
            x, dim_y, g_lower,
        )

        lby = bounds[:, 0]
        uby = bounds[:, 1]

        if np.any(lby > uby):
            log.warning("  [LL] Error: infeasible bounds in lower level")
            self.logger.log_performance(
                np.inf, np.inf, rho, alfa_max, start_times, eval_counts, zeta,
                "box", np.inf, [np.inf] * 3, self.cfg.method, "bounds",
                self.cfg.setting,
            )

            y_fallback = y if isinstance(y, np.ndarray) else None

            return LowerLevelResult(
                y=y_fallback, penalty_value=np.inf, rho=rho,
                lower_violation=np.inf, upper_violation=np.inf,
                kkt_resume=np.inf,
            )
        
        # ---- Identify general (non-bound, non-x-only) constraints ----
        exclude = np.union1d(np.union1d(b_index, g_index), x_only_index)
        gen_indices = np.setdiff1d(np.arange(dim_g), exclude)
        
        # ---- Generate starting point ---------------------------------
        y0 = self._generate_y0(y, dim_y, lby, uby, eval_counts[0])

        # Sanity check on constraint dimension
        if dim_g != np.atleast_1d(g_lower(y0)).shape[0]:
            log.warning("  [LL] Error: constraint dimension mismatch")
            return LowerLevelResult(
                y=None, penalty_value=np.inf, rho=rho,
                lower_violation=np.inf, upper_violation=np.inf,
                kkt_resume=np.inf,
            )

        # Finite bounds for random restarts (ensure lb <= ub)
        fallback = np.maximum(2.0 * np.abs(y0), FALLBACK_BOUND)
        finite_bl = np.where(np.isfinite(lby), lby, -fallback)
        finite_bu = np.where(np.isfinite(uby), uby, fallback)
            
        best_f = np.inf
        yk = None
        KKT = None
        KKT_res = [np.inf] * 3  # Fallback for the "no feasible" logging path
        status = None
        res_status = -1
        res_fun = np.inf
        y_res = None
        y0_trial = y0.flatten().copy()

        if self.cfg.LLF:
            zeta = self.cfg.zeta_bar

        # ---- Multi-start loop ----------------------------------------
        for ms in range(self.cfg.ll_multistart):
            rng_ms = np.random.default_rng(ms)

            try:
                if self.cfg.method in ("trust-constr", "SLSQP"):
                    scipy_constraints = [
                        {"type": "ineq", "fun": lambda y, i=i: -g_lower(y)[i]}
                        for i in gen_indices
                    ]
                    res_fun, y_res, res_obj = self._solve_scipy(
                        self.cfg.method, f_lower,  y0_trial,
                        bounds,  scipy_constraints, zeta,
                        eval_counts,
                    )
                    res_status = getattr(res_obj, "status", -1)

                elif self.cfg.method == "knitro":
                    res_fun, y_res, res_status, lam, kc, n_gen = \
                        self._solve_knitro(
                            f_lower, g_lower, y0_trial, bounds,
                            gen_indices, dim_y, zeta, eval_counts,
                        )

                elif self.cfg.method == "uno":
                    res_fun, y_res, res_status, res_obj, n_gen = \
                        self._solve_uno(
                            f_lower, g_lower, y0_trial, bounds,
                            gen_indices, dim_y, zeta, eval_counts,
                        )

                else:
                    raise ValueError(
                        f"Unknown solver method: {self.cfg.method}"
                    )

            except ValueError as e:
                if "array must not contain infs or NaNs" in str(e):
                    if self.cfg.verbosity >= 1:
                        log.info("  [LL] NaN/inf encountered")
                    res_fun = np.inf
                    y_res = None
                    res_status = -1
                else:
                    raise

            # ---- Accept if best so far --------------------------------
            if res_fun < best_f:

                # Extract KKT metrics depending on the solver
                if self.cfg.method == "trust-constr":
                    lambda_bound, lambda_general, l_grad, flag = \
                        self._extract_kkt_trust_constr(
                            res_obj, f_lower, g_lower, y_res,
                            lby, uby, gen_indices,
                        )
                elif self.cfg.method == "SLSQP":
                    lambda_bound, lambda_general, l_grad, flag = \
                        self._extract_kkt_slsqp(
                            res_obj, f_lower, g_lower, y_res,
                            lby, uby, gen_indices,
                        )
                elif self.cfg.method == "knitro":
                    lambda_bound, lambda_general, l_grad, flag = \
                        self._extract_kkt_knitro(
                            lam, kc, f_lower, g_lower, y_res,
                            lby, uby, gen_indices, n_gen,
                        )

                g_vals = g_lower(y_res).flatten()
                lower_violation = (
                    np.maximum(np.max(g_vals), 0)
                    if g_vals.size > 0
                    else 0.0
                )

                try:
                    if self.cfg.method == "uno":
                        KKT_res = [
                            float(res_obj.solution_stationarity),
                            float(res_obj.solution_complementarity),
                            float(res_obj.solution_primal_feasibility),
                        ]

                        flag = "UNO"
                    else:
                        _, complementarity, _, _ = \
                            compute_complementarity_metrics(
                                g_subset=g_vals[gen_indices],
                                lambda_bound=lambda_bound,
                                lambda_general=lambda_general,
                                yk=y_res, lby=lby, uby=uby,
                            )
                        KKT_res = [
                            float(np.linalg.norm(l_grad, ord=np.inf)),
                            float(complementarity),
                            float(lower_violation),
                        ]
                except Exception:
                    KKT_res = [np.inf] * 3

                if float(np.max(KKT_res)) <= zeta:
                    best_f = res_fun
                    yk = y_res.flatten()
                    status = res_status
                    KKT = KKT_res

            elif self.cfg.method == "knitro":
                # Free Knitro context even if solution is not best
                KN_free(kc)
                gc.collect()

            # Random restart (skip on last iteration)
            if ms < self.cfg.ll_multistart - 1:
                y0_trial = rng_ms.uniform(
                    low=finite_bl, high=finite_bu, size=dim_y,
                )

        # ---- No feasible solution found --------------------------------
        if yk is None:
            try:
                self.logger.log_performance(
                    np.inf, np.inf, rho, alfa_max, start_times, eval_counts, zeta,
                    "yknone", res_fun, KKT_res, self.cfg.method,
                    res_status, self.cfg.setting,
                )
            except Exception:
                self.logger.log_performance(
                    np.inf, np.inf, rho, alfa_max, start_times, eval_counts, zeta,
                    "yknone", np.inf, [np.inf] * 3, self.cfg.method,
                    "fail", self.cfg.setting,
                )

            if self.cfg.verbosity >= 3:
                log.debug("  [LL] No feasible solution found")
                if y_res is not None:
                    log.debug("       x  = %s",
                              np.array2string(x.flatten(), precision=6))
                    log.debug("       y  = %s",
                              np.array2string(y_res, precision=6))
                try:
                    log.debug("       KKT = %.2e, %.2e, %.2e  (zeta=%.2e)",
                              KKT_res[0], KKT_res[1], KKT_res[2], zeta)
                except Exception:
                    pass

            return LowerLevelResult(
                y=y0, penalty_value=np.inf, rho=rho,
                lower_violation=np.inf, upper_violation=np.inf,
                kkt_resume=np.inf,
            )

        # ---- Check feasibility at best solution ----------------------
        g_vals = g_lower(yk).flatten()
        lower_violation = (
            np.maximum(np.max(g_vals), 0) if g_vals.size > 0 else 0.0
        )

        # ---- Compute upper-level penalty -----------------------------
        if self.cfg.general:
            constr = self.prob_fun(
                x=x.flatten(), y=yk, keyf="G", keyG="general",
            ).flatten()
            if len(g_index) > 0:
                constr = np.append(
                    constr,
                    self.prob_fun(
                        x=x.flatten(), y=yk, keyf="g",
                    ).flatten()[g_index],
                )
        else:
            constr = np.array([])
            if len(g_index) > 0:
                constr = np.append(
                    constr,
                    self.prob_fun(
                        x=x.flatten(), y=yk, keyf="g",
                    ).flatten()[g_index],
                )

        if constr.size > 0 and rho is None:
            rho = np.where(
                np.maximum(0.0, constr) < 1.0,
                self.cfg.rho_init_small,
                self.cfg.rho_init_big,
            )

        f_upper = self.prob_fun(x=x.flatten(), y=yk, keyf="F")
        viol_upper = (
            np.maximum(0.0, np.max(constr)) if constr.size > 0 else 0.0
        )

        Pk = f_upper
        penalized = f_upper + (
            np.maximum(0.0, np.max(constr / rho))
            if constr.size > 0
            else 0.0
        )

        kkt_resume = float(np.max(KKT)) if KKT is not None else np.inf

        self.logger.log_performance(
            float(Pk), viol_upper, rho, alfa_max, start_times, eval_counts, zeta,
            flag, best_f, KKT, self.cfg.method, status, self.cfg.setting,
        )

        if self.cfg.verbosity >= 5:
            log.debug("  [LL] Solution details:")
            log.debug("       y*  = %s",
                      np.array2string(yk, precision=6))
            log.debug("       max lower violation = %.2e",
                      float(lower_violation))
            log.debug("       KKT resume = %.2e", kkt_resume)

        return LowerLevelResult(
            y=yk, penalty_value=penalized, rho=rho,
            lower_violation=lower_violation, upper_violation=viol_upper,
            kkt_resume=kkt_resume, meta={"F_upper": Pk},
        )
