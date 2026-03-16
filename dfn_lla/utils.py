"""Utility functions for the DFN-LLA bilevel optimizer.

Includes finite-difference gradients, Lagrangian / KKT metric helpers,
symbolic constraint extraction, dense-direction generation, and
stopping-condition checks.
"""

from __future__ import annotations

import time
from typing import Callable, Tuple

import numpy as np
import sympy as sp


# ======================================================================
# Finite-difference gradient
# ======================================================================

def fd_grad(
    fun: Callable,
    y: np.ndarray,
    h_base: float = 1e-8,
    method: str = "central",
) -> np.ndarray:
    """Approximate the gradient of *fun* at *y* via finite differences.

    Parameters
    ----------
    fun : callable
        Scalar-valued function.
    y : array
        Point at which to evaluate the gradient.
    h_base : float
        Base perturbation size.
    method : ``'central'`` | ``'complex'`` | ``'forward'``
        * ``'central'``  – (f(y+h) − f(y−h)) / 2h, O(h²).
        * ``'complex'``  – Im(f(y + i·h)) / h, O(h²), no cancellation.
        * ``'forward'``  – (f(y+h) − f(y)) / h, O(h), cheapest.

    Returns
    -------
    grad : ndarray
        Approximated gradient vector.
    """
    y = np.asarray(y, dtype=float)
    n = y.size

    # Adaptive step: scale h with |y_i| to avoid catastrophic cancellation
    h = h_base * np.maximum(1.0, np.abs(y))

    # ---- complex-step method ----
    if method == "complex":
        h_c = h_base
        grad = np.empty(n, dtype=float)
        y_c = y.astype(complex)
        for i in range(n):
            y_pert = y_c.copy()
            y_pert[i] += 1j * h_c
            try:
                grad[i] = np.imag(fun(y_pert)) / h_c
            except (TypeError, ValueError):
                fp = y.copy(); fp[i] += h[i]
                fm = y.copy(); fm[i] -= h[i]
                grad[i] = (fun(fp) - fun(fm)) / (2.0 * h[i])
        return grad

    # ---- forward differences ----
    if method == "forward":
        f0 = fun(y)
        grad = np.empty(n, dtype=float)
        for i in range(n):
            yp = y.copy(); yp[i] += h[i]
            grad[i] = (fun(yp) - f0) / h[i]
        return grad

    # ---- central differences (default) ----
    I = np.eye(n)
    Yp = y[:, None] + I * h[:, None]
    Ym = y[:, None] - I * h[:, None]
    grad = np.empty(n, dtype=float)

    # Try vectorised evaluation first
    try:
        stack = np.vstack((Yp.T, Ym.T))
        vals = np.asarray(fun(stack)).reshape(-1)
        if vals.size == 2 * n:
            return (vals[:n] - vals[n:]) / (2.0 * h)
    except Exception:
        pass

    # Sequential fallback
    for i in range(n):
        grad[i] = (fun(Yp[:, i]) - fun(Ym[:, i])) / (2.0 * h[i])
    return grad


# ======================================================================
# Lagrange-multiplier and gradient-of-Lagrangian helpers
# ======================================================================

def compute_bound_multipliers_and_grad_L(
    f_jac: np.ndarray,
    g_lower: Callable,
    yk: np.ndarray,
    lby: np.ndarray,
    uby: np.ndarray,
    lambda_gen: np.ndarray,
    gen_indices: np.ndarray,
    lambda_bound: np.ndarray | None = None,
    eps_act: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute bound multipliers and gradient of the Lagrangian.

    Given the objective gradient *f_jac*, general-constraint multipliers
    *lambda_gen*, and the point *yk*, reconstruct the bound multipliers
    (if not supplied) and evaluate ∇L.

    Returns
    -------
    lambda_bound : ndarray
        Estimated bound multipliers (positive ↔ upper bound active,
        negative ↔ lower bound active).
    grad_L : ndarray
        Gradient of the Lagrangian at *yk*.
    """
    dim_y = len(yk)

    # Weighted gradient of the general constraints
    grad_g = np.zeros(dim_y)
    for i, gi in enumerate(gen_indices):
        if lambda_gen[i] > 1e-10:
            grad_g += fd_grad(lambda y_: g_lower(y_)[gi], yk) * lambda_gen[i]

    # Bound multipliers (estimated from KKT if not provided)
    if lambda_bound is None:
        lambda_bound = np.zeros(dim_y, dtype=np.double)
        lb_active = np.isfinite(lby) & (np.abs(yk - lby) <= eps_act)
        ub_active = np.isfinite(uby) & (np.abs(uby - yk) <= eps_act)
        lambda_bound[lb_active] = -(f_jac[lb_active] + grad_g[lb_active])
        lambda_bound[ub_active] = -(f_jac[ub_active] + grad_g[ub_active])

    grad_L = f_jac + grad_g + lambda_bound
    return lambda_bound, grad_L

def estimate_lagrange_multipliers_and_grad_L(
    f_lower: Callable,
    g_lower: Callable,
    yk: np.ndarray,
    lby: np.ndarray,
    uby: np.ndarray,
    gen_indices: np.ndarray,
    eps_act: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate Lagrange multipliers and ∇L entirely via finite differences.

    This is used as a fallback when the lower-level solver does not expose
    multiplier estimates (e.g. SLSQP in degenerate cases).

    Returns
    -------
    lambda_bounds_merged : ndarray
        Combined lower/upper bound multipliers (dim_y).
    lambda_g : ndarray
        General-constraint multipliers.
    grad_L : ndarray
        Gradient of the Lagrangian.
    """
    dim_y = len(yk)
    g_vals = g_lower(yk).flatten()[gen_indices]

    # Identify active general constraints
    if gen_indices.size > 0:
        active_mask = np.abs(g_vals) <= eps_act
        active_g_idx = gen_indices[active_mask].tolist()
    else:
        active_g_idx = []

    grad_f = fd_grad(f_lower, yk)

    # Gradients of active general constraints
    g_grads_gen = []
    for gi in active_g_idx:
        g_grads_gen.append(fd_grad(lambda y_, idx=gi: g_lower(y_)[idx], yk))

    # Active bound indices
    lb_mask = np.isfinite(lby) & (np.abs(yk - lby) <= eps_act)
    ub_mask = np.isfinite(uby) & (np.abs(uby - yk) <= eps_act)
    lb_active = np.nonzero(lb_mask)[0].tolist()
    ub_active = np.nonzero(ub_mask)[0].tolist()

    # Build constraint Jacobian columns: [∇g_active, -I_lb, +I_ub]
    G_cols = []
    if g_grads_gen:
        G_cols.extend(g_grads_gen)
    if lb_active or ub_active:
        I = np.eye(dim_y, dtype=float)
        if lb_active:
            G_cols.extend(-I[lb_active])
        if ub_active:
            G_cols.extend(I[ub_active])

    # Least-squares multiplier estimate
    if G_cols:
        G = np.column_stack(G_cols)
        lam_active, *_ = np.linalg.lstsq(G, -grad_f, rcond=None)
        lam_active = np.maximum(lam_active, 0.0)
    else:
        lam_active = np.array([])

    dim_g = len(g_vals)
    lam_g = np.zeros(dim_g)
    lb_lambda_raw = np.zeros(dim_y)
    ub_lambda_raw = np.zeros(dim_y)

    if lam_active.size:
        ng = len(active_g_idx)
        nlb = len(lb_active)
        nub = len(ub_active)
        o0 = 0; o1 = ng; o2 = o1 + nlb; o3 = o2 + nub

        if ng:
            lam_g[np.asarray(active_g_idx, dtype=int)] = lam_active[o0:o1]
        if nlb:
            lb_lambda_raw[np.asarray(lb_active, dtype=int)] = lam_active[o1:o2]
        if nub:
            ub_lambda_raw[np.asarray(ub_active, dtype=int)] = lam_active[o2:o3]

    # Keep only the dominant multiplier per component
    pick_lb = np.abs(lb_lambda_raw) >= np.abs(ub_lambda_raw)
    lb_lambda_sel = np.where(pick_lb, lb_lambda_raw, 0.0)
    ub_lambda_sel = np.where(~pick_lb, ub_lambda_raw, 0.0)
    bounds_merged = lb_lambda_sel + ub_lambda_sel

    # Gradient of the Lagrangian
    grad_L = grad_f.astype(float).copy()
    if g_grads_gen:
        Gg = np.column_stack(g_grads_gen)
        lam_g_act = lam_g[np.asarray(active_g_idx, dtype=int)]
        grad_L += Gg @ lam_g_act
    grad_L += -lb_lambda_sel + ub_lambda_sel

    return bounds_merged, lam_g, grad_L


# ======================================================================
# Complementarity metrics
# ======================================================================

def compute_complementarity_metrics(
    g_subset: np.ndarray,
    lambda_bound: np.ndarray,
    lambda_general: np.ndarray,
    yk: np.ndarray,
    lby: np.ndarray,
    uby: np.ndarray,
) -> Tuple[float, float, float, float]:
    """Compute complementarity metrics for general and bound constraints.

    Returns ``(sum_max, max_max, sum_comp, max_comp)`` where *max*
    refers to the KKT max-type measure and *comp* to the complementarity
    product |λ·g|.
    """
    max_vals: list[np.ndarray] = []
    comp_vals: list[np.ndarray] = []

    # General constraints
    if lambda_general.size > 0:
        vals_gen = np.abs(np.maximum(lambda_general, g_subset))
        finite_gen = vals_gen[np.isfinite(vals_gen)]
        if finite_gen.size:
            max_vals.append(finite_gen)
        comp_gen = np.abs(lambda_general * g_subset)
        finite_cg = comp_gen[np.isfinite(comp_gen)]
        if finite_cg.size:
            comp_vals.append(finite_cg)

    # Upper-bound multipliers (λ > 0)
    mask_pos = lambda_bound > 0
    if np.any(mask_pos):
        lbp = lambda_bound[mask_pos]
        vals_pos = np.abs(np.maximum(-lbp, yk[mask_pos] - uby[mask_pos]))
        finite_pos = vals_pos[np.isfinite(vals_pos)]
        if finite_pos.size:
            max_vals.append(finite_pos)
        comp_pos = np.abs(lbp * (yk[mask_pos] - uby[mask_pos]))
        fc_pos = comp_pos[np.isfinite(comp_pos)]
        if fc_pos.size:
            comp_vals.append(fc_pos)

    # Lower-bound multipliers (λ < 0)
    mask_neg = lambda_bound < 0
    if np.any(mask_neg):
        lbn = lambda_bound[mask_neg]
        vals_neg = np.abs(np.maximum(lbn, -(yk[mask_neg] - lby[mask_neg])))
        finite_neg = vals_neg[np.isfinite(vals_neg)]
        if finite_neg.size:
            max_vals.append(finite_neg)
        comp_neg = np.abs(lbn * (yk[mask_neg] - lby[mask_neg]))
        fc_neg = comp_neg[np.isfinite(comp_neg)]
        if fc_neg.size:
            comp_vals.append(fc_neg)

    sum_max = max_max = sum_comp = max_comp = 0.0
    if max_vals:
        conc = np.concatenate(max_vals)
        sum_max = float(conc.sum())
        max_max = float(conc.max())
    if comp_vals:
        conc_c = np.concatenate(comp_vals)
        sum_comp = float(conc_c.sum())
        max_comp = float(conc_c.max())

    return sum_max, max_max, sum_comp, max_comp


# ======================================================================
# Symbolic constraint analysis
# ======================================================================

def symbolic_problem(
    prob_fun: Callable,
    x: np.ndarray,
    dim_y: int,
) -> Tuple[list, sp.Matrix]:
    """Build a symbolic representation of the lower-level constraints.

    Temporarily monkey-patches ``np.exp/sin/cos/log`` with their SymPy
    counterparts so that the problem function can be evaluated symbolically.

    .. warning::

       This function is **not thread-safe** because it temporarily replaces
       ``numpy`` transcendentals with ``sympy`` equivalents.  Call it only
       from a single thread at a time.

    Returns
    -------
    y_sym : list of sympy.Symbol
        Symbolic lower-level variables.
    g_sym : sympy.Matrix
        Symbolic constraint vector g(x, y).
    """
    y_sym = sp.symbols(f"y0:{dim_y}")

    np_overrides = {
        "exp": np.exp,
        "sin": np.sin,
        "cos": np.cos,
        "log": np.log,
    }
    np.exp = sp.exp   # type: ignore[assignment]
    np.sin = sp.sin   # type: ignore[assignment]
    np.cos = sp.cos   # type: ignore[assignment]
    np.log = sp.log   # type: ignore[assignment]
    try:
        g_sym = prob_fun(x=x, y=np.array(y_sym, dtype=object), keyf="g")
    finally:
        np.exp = np_overrides["exp"]  # type: ignore[assignment]
        np.sin = np_overrides["sin"]  # type: ignore[assignment]
        np.cos = np_overrides["cos"]  # type: ignore[assignment]
        np.log = np_overrides["log"]  # type: ignore[assignment]

    if isinstance(g_sym, np.ndarray):
        g_sym = sp.Matrix([sp.sympify(e) for e in g_sym.flatten()])
    return y_sym, g_sym


def symbolic_constraint_analysis(
    prob_fun: Callable,
    dim_x: int,
    dim_y: int,
) -> Tuple[tuple, tuple, sp.Matrix]:
    """Build a full symbolic representation of the lower-level constraints.

    Creates symbolic variables for **both** *x* and *y* and evaluates the
    constraint function ``g(x, y)`` symbolically.  This is useful for
    detecting constraints that depend only on *x* and tightening
    upper-level bounds accordingly.

    Temporarily monkey-patches ``np.exp/sin/cos/log`` with their SymPy
    counterparts (same caveat as :func:`symbolic_problem`).

    Returns
    -------
    x_syms : tuple of sympy.Symbol
        Symbolic upper-level variables.
    y_syms : tuple of sympy.Symbol
        Symbolic lower-level variables.
    g_sym : sympy.Matrix
        Symbolic constraint vector ``g(x, y)``.
    """
    x_syms = sp.symbols(f"x0:{dim_x}")
    y_syms = sp.symbols(f"y0:{dim_y}")

    np_overrides = {
        "exp": np.exp,
        "sin": np.sin,
        "cos": np.cos,
        "log": np.log,
    }
    np.exp = sp.exp   # type: ignore[assignment]
    np.sin = sp.sin   # type: ignore[assignment]
    np.cos = sp.cos   # type: ignore[assignment]
    np.log = sp.log   # type: ignore[assignment]
    try:
        g = prob_fun(
            np.array(x_syms, dtype=object),
            np.array(y_syms, dtype=object),
            "g",
        )
    finally:
        np.exp = np_overrides["exp"]  # type: ignore[assignment]
        np.sin = np_overrides["sin"]  # type: ignore[assignment]
        np.cos = np_overrides["cos"]  # type: ignore[assignment]
        np.log = np_overrides["log"]  # type: ignore[assignment]

    if isinstance(g, np.ndarray):
        g = sp.Matrix([sp.sympify(e) for e in g.flatten()])
    return x_syms, y_syms, g


def tighten_x_bounds(
    g_sym: sp.Matrix,
    x_syms: tuple,
    y_syms: tuple,
    bounds: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tighten upper-level box bounds using *x*-only lower-level constraints.

    Scans the symbolic constraint vector for inequalities of the form
    ``c·xᵢ + d ≤ 0`` (single upper-level variable, linear) and updates
    the corresponding bound in *bounds*.  Constraints that involve
    **multiple** *x* variables (but no *y*) are collected in *g_index*.

    Parameters
    ----------
    g_sym : sympy.Matrix
        Symbolic constraint vector ``g(x, y)``.
    x_syms, y_syms : tuple of sympy.Symbol
        Symbolic upper- and lower-level variables.
    bounds : ndarray, shape (n_x, 2)
        Box bounds ``[lower, upper]`` on *x* — **modified in place**.

    Returns
    -------
    bounds : ndarray
        Updated bounds (same array).
    g_index : ndarray of int
        Indices of *x*-only constraints with more than one *x* variable.
    """
    g_index = np.array([], dtype=int)
    for j, g in enumerate(g_sym):
        if g.free_symbols & set(y_syms):
            continue
        x_in_g = g.free_symbols & set(x_syms)
        if len(x_in_g) == 1:
            xi = x_in_g.pop()
            i = list(x_syms).index(xi)
            c = sp.diff(g, xi)
            d = g - c * xi
            if c.is_number and d.is_number:
                c_val, d_val = float(c), float(d)
                if c_val > 0:
                    bounds[i, 1] = min(bounds[i, 1], -d_val / c_val)
                elif c_val < 0:
                    bounds[i, 0] = max(bounds[i, 0], -d_val / c_val)
        elif len(x_in_g) > 1:
            g_index = np.append(g_index, j)
    return bounds, g_index


def extract_bounds_from_constraints(
    g_sym: sp.Matrix,
    y_syms: list,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Identify simple bound constraints within the symbolic constraint vector.

    Constraints of the form  ``a * y_i + b <= 0`` (single variable, linear)
    are detected and converted into bounds on ``y_i``.

    Returns
    -------
    bounds : ndarray, shape (dim_y, 2)
        Lower and upper bounds for each ``y`` variable.
    bound_indices : ndarray
        Indices of constraints identified as simple bounds.
    x_only_indices : ndarray
        Indices of constraints that depend only on *x* (not *y*).
    """
    dim_y = len(y_syms)
    bounds = np.hstack((
        np.full((dim_y, 1), -np.inf),
        np.full((dim_y, 1), np.inf),
    ))
    bound_indices = np.array([], dtype=int)
    x_only_indices = np.array([], dtype=int)

    for j, g in enumerate(g_sym):
        y_in_g = g.free_symbols & set(y_syms)

        if len(y_in_g) == 0:
            x_only_indices = np.append(x_only_indices, j)
            continue

        if len(y_in_g) == 1:
            yi = y_in_g.pop()
            i = y_syms.index(yi)
            coeff = sp.diff(g, yi)
            const = g - coeff * yi
            if coeff.is_number and const.is_number:
                bound_indices = np.append(bound_indices, j)
                c_val = float(coeff)
                k_val = float(const)
                if c_val > 0:
                    ub = -k_val / c_val
                    if ub == -0.0:
                        ub = 0.0
                    bounds[i] = (bounds[i, 0], min(bounds[i, 1], ub))
                elif c_val < 0:
                    lb = -k_val / c_val
                    bounds[i] = (max(bounds[i, 0], lb), bounds[i, 1])
                    

    return bounds, bound_indices, x_only_indices


# ======================================================================
# Dense-direction generation (orthonormal basis)
# ======================================================================

def gen_base(d: np.ndarray) -> np.ndarray:
    """Build an initial basis matrix with *d* as the first column.

    The remaining columns are taken from the identity matrix, skipping the
    row index where ``|d|`` is largest (to ensure linear independence).

    Parameters
    ----------
    d : ndarray, shape ``(n,)``
        First direction vector.

    Returns
    -------
    ndarray, shape ``(n, n)``
        Square matrix whose first column is *d* and whose remaining
        columns span the complement.
    """
    n = len(d)
    ind = int(np.argmax(np.abs(d)))
    H = np.zeros((n, n), dtype=np.double)
    H[:, 0] = d
    H[0:ind, 1:ind + 1] = np.eye(ind, dtype=np.double)
    H[ind + 1:, ind + 1:] = np.eye(n - ind - 1, dtype=np.double)
    return H


def gram_schmidt(H: np.ndarray) -> np.ndarray:
    """Classical Gram-Schmidt orthonormalisation of the columns of *H*.

    Columns that become numerically zero (norm ≤ 1e-24) after
    projection are set to the zero vector.

    Parameters
    ----------
    H : ndarray, shape ``(n, k)``
        Input matrix.

    Returns
    -------
    ndarray, shape ``(n, k)``
        Orthonormal matrix ``Q`` with the same column span as *H*
        (up to rank deficiency).
    """
    Q = np.copy(H)
    n = Q.shape[1]
    Q[:, 0] /= np.linalg.norm(Q[:, 0])
    for i in range(1, n):
        proj = Q[:, :i] @ (Q[:, :i].T @ Q[:, i])
        Q[:, i] -= proj
        norm = np.linalg.norm(Q[:, i])
        if norm <= 1e-24:
            Q[:, i] = 0.0
        else:
            Q[:, i] /= norm
    return Q


# ======================================================================
# Stopping criteria
# ======================================================================

def stopping_reason(
    alpha_max: float,
    eval_counts: list,
    iteration: int,
    tol: float,
    n_upper_eval_max: int,
    cpu_start: float,
    max_iter: int,
    max_cpu: float,
) -> str | None:
    """Check the four stopping criteria and return a message if any is met.

    Parameters
    ----------
    alpha_max : float
        Current maximum step-size across all directions.
    eval_counts : list
        ``[n_upper_evals, n_lower_evals]``.
    iteration : int
        Current outer iteration count.
    tol : float
        Minimum step-size tolerance (``alpha_min``).
    n_upper_eval_max : int
        Maximum upper-level function evaluation budget.
    cpu_start : float
        CPU-time timestamp at solver start (from ``time.process_time()``).
    max_iter : int
        Maximum number of outer iterations.
    max_cpu : float
        CPU-time limit in seconds.

    Returns
    -------
    str or None
        A human-readable stopping message, or ``None`` if no criterion
        is met and the solver should continue.
    """
    if alpha_max <= tol:
        return "Stopping: maximum step-size below tolerance"
    if eval_counts[0] > n_upper_eval_max:
        return "Stopping: upper-level function evaluation budget exceeded"
    if iteration > max_iter:
        return "Stopping: iteration limit reached"
    if (time.process_time() - cpu_start) > max_cpu:
        return "Stopping: CPU time limit exceeded"
    return None
