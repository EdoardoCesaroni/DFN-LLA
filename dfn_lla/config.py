"""Configuration dataclasses for the DFN-LLA bilevel optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Callable

import numpy as np


@dataclass
class BilevelConfig:
    """Configuration for the DFN-LLA bilevel optimization solver.

    This dataclass controls all algorithmic parameters of the derivative-free
    bilevel optimization method described in::

        E. Cesaroni, G. Liuzzi, S. Lucidi,
        "Derivative-Free Bilevel Optimization with Inexact Lower-Level Solutions"

    The algorithm performs a direct-search at the upper level and delegates
    the lower-level problem to a user-chosen solver, with the lower-level
    tolerance (``zeta``) adapted throughout the optimization.

    Algorithm variants
    ------------------
    Three boolean flags select the variant:

    * **MS** (multiple step-sizes): each direction has its own step size.
      When ``False``, a single shared step-size is used and the orthonormal
      dense basis drives the search.
    * **NL** (no extrapolation): the linesearch does **not** perform the
      expansion phase after a successful step.
    * **LLF** (lower-level fixed): the lower-level tolerance is kept at
      ``zeta_bar`` throughout (no adaptive refinement).

    Lower-level solvers
    -------------------
    Supported solvers (``method`` parameter):

    * ``"uno"`` – UNO/filterSQP (default). Requires `unopy`. Returns full
      KKT stationarity metrics directly.
    * ``"knitro"`` – Artelys Knitro. Requires a valid license. Also returns
      KKT metrics natively.
    * ``"SLSQP"`` / ``"trust-constr"`` – SciPy solvers. KKT metrics are
      reconstructed via finite differences.

    Any solver that respects the lower-level tolerance as stopping criterion
    can be plugged in.
    """

    # ---- Lower-level accuracy ------------------------------------------------
    zeta_bar: float = 1e-6
    """Target (minimum) lower-level tolerance."""

    zeta_0: float = 0.1
    """Initial lower-level tolerance."""

    general: bool = False
    """If ``True``, the upper-level problem has general nonlinear constraints
    handled through an exact penalty approach."""

    # ---- Algorithm variant flags ---------------------------------------------
    MS: bool = True
    """Enable *multiple step-sizes* mode (one per direction)."""

    NL: bool = False
    """Enable *no extrapolation* mode."""

    LLF: bool = False
    """Enable *lower-level fixed* tolerance mode."""

    # ---- Evaluation cache -------------------------------------
    enable_cache: bool = False

    # ---- Dense direction management ------------------------------------------
    dense_threshold: float = 1e-1
    """Step-size threshold below which dense (Sobol/Halton) directions are activated."""

    step_reset_factor: float = 1.0
    """Factor applied to mean step sizes when switching to dense directions."""

    threshold_decay: float = 0.5
    """Multiplicative decay applied to ``dense_threshold`` after each switch."""

    # ---- Derived setting label (not user-supplied) ---------------------------
    setting: str = field(init=False)

    def __post_init__(self) -> None:
        """Build the human-readable ``setting`` label from the variant flags."""
        tag = "DFN"
        if self.MS:
            tag = "MS-" + tag
        if self.NL:
            tag += "-NL"
        tag += "-LLF" if self.LLF else "-LLA"
        self.setting = tag
        if self.enable_cache:
            self.setting += "_cache_enabled"
        else:
            self.setting += "_no_cache"

        if self.sequence_type not in (1, 2):
            raise ValueError(
                f"sequence_type must be 1 (Halton) or 2 (Sobol), "
                f"got {self.sequence_type}"
            )

        _VALID_Y0_STRINGS = {"previous", "random", "zeros", "ones"}
        if self.y0_strategy not in _VALID_Y0_STRINGS:
            raise ValueError(
                f"y0_strategy must be one of {_VALID_Y0_STRINGS}, "
                f"got {self.y0_strategy!r}"
            )

        _VALID_METHODS = {"uno", "SLSQP", "trust-constr", "knitro"}
        if self.method not in _VALID_METHODS:
            raise ValueError(
                f"method must be one of {_VALID_METHODS}, "
                f"got {self.method!r}"
            )

    # ---- Lower-level solver --------------------------------------------------
    ll_multistart: int = 1
    """Number of random restarts for the lower-level solver."""

    sequence_type: int = 2
    """Low-discrepancy sequence for dense directions (1 = Halton, 2 = Sobol)."""

    method: str = "uno"
    """Lower-level solver backend: ``'uno'``, ``'SLSQP'``, ``'trust-constr'``,
    or ``'knitro'``."""

    # ---- Resource limits -----------------------------------------------------
    n_upper_eval_max: int = 1500
    """Maximum number of upper-level function evaluations."""

    max_iter: int = 3000
    """Maximum number of outer iterations."""

    max_cpu_time: float = 3600.0 * 2.5
    """CPU-time limit in seconds."""

    # ---- Logging / verbosity -------------------------------------------------
    logfile: bool | str = False
    """Controls CSV logging.  ``False`` disables it; ``True`` auto-names the
    CSV after the problem; a string sets the filename explicitly."""

    verbosity: int = 2
    """Print level: 0 = silent, 1 = summary, 2 = per-iteration, 3+ = debug."""

    # ---- Reproducibility -----------------------------------------------------
    seed: int = 126
    """Base random seed."""

    # ---- Initial lower-level guess -------------------------------------------
    y0_strategy: str = "previous"
    """Strategy for the lower-level initial guess.

    Accepted values:

    * ``'previous'`` *(default)* — warm-start from the previous
      lower-level solution.  On the very first evaluation
      (when no previous *y* exists) a random point is generated
      automatically. To supply an explicit first-iteration guess, pass it via
      :meth:`BilevelOptimizer.solve(x0, y0=...)` instead.

    * ``'random'`` — generate a random point (uniform within bounds)
      **at every** upper-level evaluation.
    * ``'zeros'`` — use ``np.zeros(n_y)`` at every evaluation.
    * ``'ones'`` — use ``np.ones(n_y)`` at every evaluation.

    All modes require that the problem function implements
    ``keyf='dim'`` so that the solver can determine ``n_y``.
    """

    # ---- Upper-level penalty parameters --------------------------------------
    rho_init_small: float = 1e-3
    """Initial penalty parameter for mildly violated upper-level constraints."""

    rho_init_big: float = 1e-1
    """Initial penalty parameter for heavily violated constraints."""

    rho_shrink_factor: float = 1e-2
    """Multiplicative shrink factor for the penalty parameters."""

    # ---- Zeta adaptation -----------------------------------------------------
    theta_1: float = 0.5
    """Reduction factor for the lower-level tolerance ζ."""

    # ---- Linesearch parameters -----------------------------------------------
    monotone: bool = False
    """If ``True``, use monotone sufficient decrease during extrapolation."""

    forcing_gamma: float = 1e-6
    """Forcing-function coefficient: f(x+αd) < f(x) − γ α²."""

    theta: float = 0.5
    """Step-size contraction factor after a failed linesearch."""

    delta: float = 0.5
    """Inverse expansion factor for extrapolation (step / δ expands)."""

    sigma: float = 1e-18
    """Constant relating the minimum step-size to ``zeta_bar``:
    α_min = (σ · ζ̄)^{1/3}."""

    # ---- Optional user callback ----------------------------------------------
    iteration_callback: Optional[Callable[[dict], None]] = None
    """Callback invoked every 50 iterations with a dict of current state."""

    def alpha_min(self) -> float:
        """Minimum step-size: ``(sigma * zeta_bar) ** (1/3)``."""
        return (self.sigma * self.zeta_bar) ** (1 / 3)


# ---------------------------------------------------------------------------
# Solver state & result containers
# ---------------------------------------------------------------------------

@dataclass
class SolverState:
    """Mutable state tracked across iterations of the bilevel solver."""

    iteration: int = 0
    n_upper_evals: int = 0
    n_lower_evals: int = 0
    zeta: float = 0.0
    alpha_max: float = 1.0
    objective_value: float = float("inf")
    stop_flag: Optional[str] = None


@dataclass
class LowerLevelResult:
    """Result returned by a single lower-level solve.

    Attributes
    ----------
    y : array or None
        Lower-level solution vector (``None`` on failure).
    penalty_value : float
        Penalized upper-level objective ``P(x, ζ)``.
    rho : array or None
        Current penalty parameters for upper-level constraints.
    lower_violation : float
        Maximum lower-level constraint violation.
    upper_violation : float
        Maximum upper-level constraint violation.
    kkt_resume : float
        Aggregate KKT residual of the lower-level solution.
    meta : dict
        Solver-specific metadata (e.g. raw upper-level objective ``F_upper``).
    """

    y: Optional[np.ndarray]
    penalty_value: float
    rho: Optional[np.ndarray]
    lower_violation: float
    upper_violation: float
    kkt_resume: float
    meta: dict = field(default_factory=dict)


@dataclass
class OptimizationResult:
    """Final result of a bilevel optimization run.

    Attributes
    ----------
    x : array
        Best upper-level solution found.
    y : array or None
        Corresponding lower-level solution.
    f : float
        Best penalized objective value.
    f0 : float
        Objective value at the starting point.
    stop_flag : str
        Human-readable stopping reason.
    kkt_resume : float
        Lower-level KKT residual at the solution.
    state : SolverState
        Full solver state at termination.
    """

    x: np.ndarray
    y: Optional[np.ndarray]
    f: float
    f0: float
    stop_flag: str
    kkt_resume: float
    state: SolverState
