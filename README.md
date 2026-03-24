# DFN-LLA

**Derivative-Free Bilevel Optimization with Inexact Lower-Level Solutions**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: Academic](https://img.shields.io/badge/license-Academic%20%26%20Research-green.svg)](LICENSE)

A Python solver for bilevel optimization problems that is
**derivative-free** at the upper level and uses adaptive (inexact)
lower-level solves. Implements the algorithm described in:

> E. Cesaroni, G. Liuzzi, S. Lucidi,
> *"Derivative-Free Bilevel Optimization with Inexact Lower-Level Solutions"*, 2026.

The package ships with problems from the
[BOLIBver2](https://biopt.github.io/bolib/) benchmark library.

---

## Table of contents

- [Problem formulation](#problem-formulation)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Defining your own problem](#defining-your-own-problem)
- [Algorithm variants](#algorithm-variants)
- [Configuration reference](#configuration-reference)
- [Logging and output](#logging-and-output)
- [Benchmark suite](#benchmark-suite)
- [Citation](#citation)
- [License](#license)

---

## Problem formulation

DFN-LLA solves bilevel problems of the form

$$
\begin{aligned}
\min_{x \in [\ell,u]} \quad & F(x, y) \\
\text{s.t.} \quad 
& G(x,y) \le 0, \\
& y = y(x) \in \arg\min_{y} \{ f(x,y) : g(x,y) \le 0 \}.
\end{aligned}
$$

| Symbol          | Meaning                                   |
|-----------------|-------------------------------------------|
| $x \in \mathbb{R}^{n_x}$ | Upper-level (leader) variables |
| $y \in \mathbb{R}^{n_y}$ | Lower-level (follower) variables |
| $F(x, y)$       | Upper-level objective                    |
| $G(x, y) \le 0$ | Upper-level constraints                  |
| $f(x, y)$       | Lower-level objective                    |
| $g(x, y) \le 0$ | Lower-level constraints                  |
| $[\ell, u]$     | Box bounds on $x$                        |

The algorithm uses derivative-free linesearch at the
upper level (no gradients of $F$ needed), while the lower-level problem
is solved by a standard NLP solver to a tolerance $\zeta$ that is
**progressively refined** from $\zeta_0$ toward a target $\bar\zeta$.

---

## Installation

```bash
git clone https://github.com/EdoardoCesaroni/DFN-LLA.git
cd DFN-LLA
python -m pip install -e .               # core (numpy, scipy, sympy)
python -m pip install -e ".[benchmark]"  # + pandas, openpyxl, tqdm, matplotlib
```

### Lower-level solver backends

At least one must be available:

| Backend          | Install                                | Notes |
|------------------|----------------------------------------|-------|
| **Uno** (default)| `pip install unopy`                    | Wraps Uno/filterSQP; provides native KKT metrics |
| **Knitro**       | Requires a valid Artelys licence       | Also provides native KKT metrics |
| **SLSQP**        | Included in SciPy                      | KKT metrics reconstructed via finite differences |
| **trust-constr** | Included in SciPy                      | Same as SLSQP |

---

## Quick start

### Solve a bundled benchmark problem

```python
import numpy as np
from dfn_lla import BilevelConfig, BilevelOptimizer, get_problem_info

# 1. Import the problem function
from test_problems.Box.Convex.BardBook1998 import BardBook1998

# 2. Retrieve metadata from the built-in problem library
_, dims, xy0, Ff = get_problem_info("BardBook1998")
dim_x, dim_y = dims[0], dims[1]   # dims = [n_x, n_y, n_G, n_g]

# 3. Extract bounds and starting point
box    = BardBook1998(np.zeros(dim_x), np.zeros(dim_y), "G")
bl, bu = box[:, 0], box[:, 1]
x0 = np.array(xy0[:dim_x], dtype=float)
y0 = np.array(xy0[dim_x:], dtype=float)

# 4. Configure and run
cfg = BilevelConfig(zeta_bar=1e-6, method="uno")
opt = BilevelOptimizer(BardBook1998, bl, bu, cfg)
result = opt.solve(x0, y0)

print(f"F* = {result.f:.6e},  x* = {result.x},  y* = {result.y}")
```

### Command-line helper

```bash
python examples/solve_single.py BardBook1998
python examples/solve_single.py --method SLSQP --zeta-bar 1e-9 BardBook1998
```

Run `python examples/solve_single.py --help` for all options.

---

## Defining your own problem

**Unconstrained upper level.**
Unconstrained problems are treated as box-constrained with
$\ell_i = -\infty$, $u_i = +\infty$ for every component.

**General upper-level constraints.**
Problems with constraints $G(x, y) \le 0$ are supported
via an exact-penalty reformulation (set `general=True` in `BilevelConfig`:
[dfn_lla/config.py](dfn_lla/config.py)).

Supply any callable with the following signature:

```python
def my_problem(x, y, keyf, keyG=None):
    """
    Parameters
    ----------
    x : ndarray, shape (n_x,)
    y : ndarray, shape (n_y,)
    keyf : str
        Selects the quantity to return (see table below).
    keyG : str or None
        Only used when general upper-level constraints exist.
        "box"     → return box bounds only.
        "general" → return general constraint values only.
        None      → return all upper constraints.
    """
    ...
```

Always required:

| `keyf`  | Returns                                                                         |
|---------|---------------------------------------------------------------------------------|
| `"F"`   | Upper-level objective $F(x, y)$ — scalar                                        |
| `"f"`   | Lower-level objective $f(x, y)$ — scalar                                        |
| `"g"`   | Lower-level constraints $g(x, y) \le 0$ — array of shape $(n_g, 1)$; empty if $n_g = 0$ |
| `"dim"` | Dimension tuple `(n_x, n_y, n_G, n_g)`                                          |

`keyf = "G"` — behaviour depends on whether the problem is **box-only** or **general**:

**Box-only problems** (`general=False`): no `keyG` argument in the signature.

| `keyf` | Returns                                                                  |
|--------|--------------------------------------------------------------------------|
| `"G"`  | Box bounds on $x$: array of shape $(n_x, 2)$ with columns $[\ell, u]$   |

**General-constraint problems** (`general=True`): `keyG` selects what to return.

| `keyf` | `keyG`      | Returns                                                                   |
|--------|-------------|---------------------------------------------------------------------------|
| `"G"`  | `"box"`     | Box bounds on $x$: array of shape $(n_x, 2)$ with columns $[\ell, u]$    |
| `"G"`  | `"general"` | General constraint values $G(x, y) \le 0$ — array of shape $(n_G^{\rm gen}, 1)$ |
| `"G"`  | `None`      | All upper-level constraints as inequalities — array of shape $(n_G, 1)$  |

### Minimal example

```python
import numpy as np
from dfn_lla import BilevelConfig, BilevelOptimizer

def my_bilevel(x, y, keyf, keyG=None):
    if keyf == "F":
        return (x[0] - 1)**2 + y[0]**2
    elif keyf == "f":
        return (y[0] - x[0])**2
    elif keyf == "G":
        return np.array([[-5, 5]])       # bounds on x
    elif keyf == "g":
        return np.array([y[0] - 3.0])    # y ≤ 3
    elif keyf == "dim":
        return (1, 1, 2, 1)

bl, bu = np.array([-5.0]), np.array([5.0])
cfg = BilevelConfig(zeta_bar=1e-6, method="SLSQP")
opt = BilevelOptimizer(my_bilevel, bl, bu, cfg)
result = opt.solve(np.array([0.0]), y0=np.array([0.0]))
print(result.f, result.x, result.y)
```

### Problem library

The helper `get_problem_info()` provides metadata (dimensions, starting
points, best-known optima) for the 160+ bundled benchmark problems:

```python
from dfn_lla import get_problem_info

name, dims, xy0, Ff = get_problem_info("BardBook1998")
# dims = [n_x, n_y, n_G, n_g]
# xy0  = default starting point (x0 ; y0)
# Ff   = [F*, f*, status]   (1 = global, 2 = best known, 0 = unknown)
```

---

## Algorithm variants

Three boolean flags on `BilevelConfig` select the variant:

| Flag  | Setting label    | Effect |
|-------|------------------|--------|
| `MS=True` (default) | **MS-DFN-LLA** | Each direction has its own step-size |
| `MS=False`           | **DFN-LLA**    | One shared step-size |
| `NL=True`            | **MS-DFN-NL-LLA** | Linesearch skips the extrapolation phase |
| `LLF=True`           | **MS-DFN-LLF** | Lower-level tolerance fixed at $\bar\zeta$ |

Flags can be combined. The derived label is stored in `cfg.setting`.

---

## Configuration reference

All parameters are fields of `BilevelConfig`. Only `zeta_bar` and
`method` typically need tuning; the rest have sensible defaults.

| Parameter            | Default    | Description |
|----------------------|------------|-------------|
| `zeta_bar`           | `1e-6`     | Target lower-level tolerance $\bar\zeta$ |
| `zeta_0`             | `0.1`      | Initial lower-level tolerance |
| `method`             | `"uno"`    | LL solver: `"uno"`, `"SLSQP"`, `"trust-constr"`, `"knitro"` |
| `y0_strategy`        | `"previous"` | LL warm-start: `"previous"`, `"random"`, `"zeros"`, `"ones"` |
| `general`            | `False`    | Enable general upper-level constraints |
| `n_upper_eval_max`   | `1500`     | Max upper-level evaluations |
| `max_iter`           | `3000`     | Max outer iterations |
| `max_cpu_time`       | `9000`    | CPU-time limit (seconds) |


See the `BilevelConfig` docstrings in
[dfn_lla/config.py](dfn_lla/config.py) for the complete parameter list
(linesearch tuning, penalty parameters, dense-direction settings, etc.).

---

## Logging and output

### Console verbosity

| Level | Output |
|-------|--------|
| **0** | Silent |
| **1** | Summary: start banner, per-iteration objective, stop reason |
| **2** | Per-iteration coordinates, success/fail per direction |
| **3+** | Linesearch internals, specific LL solver statistics |


### Return object

`BilevelOptimizer.solve()` returns an `OptimizationResult` with
attributes `x`, `y`, `f`, `f0`, `stop_flag`, `kkt_resume`, and `state`
(a `SolverState` with iteration counts and tolerance info).
See [dfn_lla/config.py](dfn_lla/config.py) for full attribute documentation.

---

## Benchmark suite

[scripts/run_benchmark.py](scripts/run_benchmark.py) solves all problems
under `test_problems/` and writes an **Excel summary** per folder.

```bash
# Default run
python scripts/run_benchmark.py

# Custom run
python scripts/run_benchmark.py \
    --folders Box Unconstrained \
    --zeta-bar 1e-9 \
    --method SLSQP \
    --max-evals 1500

# Per-problem CSV logs + parallel execution
python scripts/run_benchmark.py --save-csv --parallel
```

Run `python scripts/run_benchmark.py --help` for all CLI options.

---

## Citation

If you use this software in your research, please cite:

```bibtex
@misc{cesaroni2026derivativefreebileveloptimizationinexact,
      title={Derivative-Free Bilevel Optimization with Inexact Lower-Level Solutions}, 
      author={Edoardo Cesaroni and Giampaolo Liuzzi and Stefano Lucidi},
      year={2026},
      eprint={2603.20759},
      archivePrefix={arXiv},
      primaryClass={math.OC},
      url={https://arxiv.org/abs/2603.20759}, 
}
```

---

## License

This software is released under an **Academic and Research License**.
Commercial use requires prior written permission from the authors.
See [LICENSE](LICENSE) for full terms.
