import numpy as np
from scipy import sparse

from skfem import MeshTri, Basis, ElementTriP1, BilinearForm, asm
from skfem.models.poisson import laplace

rate = 0.6

# Note:
# - The third arg `w` is part of skfem's BilinearForm API (geometry/quadrature & user data).
# - It's unused here because the mass coefficient is constant (=1), NOT because the domain is the unit square.
# - Geometry (Jacobian, weights) is handled internally during assembly.
# - If you had a spatially varying coefficient m(x, y), you'd use w.x in the integrand, e.g.:
#   @BilinearForm
#   def mass_op_var(u, v, w):
#       m = 1.0 + 0.5 * (w.x[0] > 0.0)  # example: piecewise constant in x
@BilinearForm
def mass_op(u, v, _):
    return u * v


def OptimalControl_data(rate: float):
    # --- mesh on square [-1, 1] x [-1, 1], approximate hmax ≈ rate ---
    # domain size = 2, subdivisions N ≈ 2 / rate
    N = max(2, int(np.ceil(2.0 / float(rate))))
    grid = np.linspace(-1.0, 1.0, N + 1)
    mesh = MeshTri.init_tensor(grid, grid)  # structured triangular mesh

    # p: 2 x n array of node coordinates, consistent with MATLAB's mesh.p
    p = mesh.p
    n = p.shape[1]

    # --- assemble matrices ---
    basis = Basis(mesh, ElementTriP1())

    # Stiffness: ∫ (∇u · ∇v) + reaction: ∫ (u v)
    K_diff = asm(laplace, basis)
    K_reac = asm(mass_op, basis)  # reaction coefficient a = 1
    K_full = (K_diff + K_reac).tocsr()

    # Mass matrix (consistent): ∫ (u v)
    M_full = asm(mass_op, basis).tocsr()

    # Lumped mass: diag(sum of rows of M)
    Ml_full = sparse.diags(M_full.sum(axis=1).A.ravel(), 0, shape=(n, n), format="csr")

    # --- interior nodes (exclude boundary nodes) ---
    x, y = p[0], p[1]
    tol = 1e-12
    is_bnd = (np.isclose(x, -1.0, atol=tol) |
              np.isclose(x,  1.0, atol=tol) |
              np.isclose(y, -1.0, atol=tol) |
              np.isclose(y,  1.0, atol=tol))
    ip = np.flatnonzero(~is_bnd)
    ni = ip.size

    # Reduced matrices
    W = M_full[ip[:, None], ip]
    Ml = Ml_full[ip[:, None], ip]
    K = K_full[ip[:, None], ip]

    # Operators for lower-level problem
    U = Ml
    C = sparse.eye(ni, format="csr")
    A = K
    B = Ml

    # Bounds
    ua = -10.0 * np.ones(ni)
    ub = 10.0 * np.ones(ni)

    # Actions P and Q
    def p1(z):
        return 10.0 * np.exp(-(((z[0] - 0.7) ** 2 + (z[1] - 0.3) ** 2) * 5.0))

    def p2(z):
        return 10.0 * np.exp(-(((z[0] + 0.4) ** 2 + (z[1] - 0.5) ** 2) * 10.0))

    P_full_col1 = p1(p)   # shape (n,)
    P_full_col2 = p2(p)   # shape (n,)
    P = np.column_stack((P_full_col1[ip], P_full_col2[ip]))  # (ni, 2)
    Q = sparse.csr_matrix((ni, 2))

    Pt = P.T                      # (2, ni)
    Qt = Q.T.tocsr()              # (2, ni)
    Ct = C.T.tocsr()              # (ni, ni)

    # Upper-level objective setup
    target = (0.2 * P_full_col1 + 0.3 * P_full_col2)  # shape (n,)

    k = np.array([-0.1, -0.3], dtype=float).reshape(-1, 1)
    sigma = 1e-2

    # Quadratic terms
    # fxx = Pt*W*P + sigma*Qt*U*Q
    fxx = Pt @ (W @ P) + sigma * (Qt @ (U @ Q)).toarray()  # (2, 2)

    # fxy = -[Pt*W*C, sigma*Qt*U]'
    Ablk = Pt @ (W @ C)               # (2, ni), dense
    Bblk = (sigma * (Qt @ U)).toarray()  # (2, ni), dense
    fxy = -np.hstack([Ablk, Bblk]).T  # ((2*ni), 2)

    # fyy = [Ct*W*C, 0; 0, sigma*U]
    TL = Ct @ (W @ C)                 # (ni, ni), sparse
    TR = sparse.csr_matrix((ni, ni))
    BL = sparse.csr_matrix((ni, ni))
    BR = sigma * U
    fyy = sparse.bmat([[TL, TR],
                       [BL, BR]], format="csr")  # ((2*ni), (2*ni))

    # Package results mirroring MATLAB struct
    data = {
        "K_full": K_full,
        "M_full": M_full,
        "W": W,
        "U": U,
        "C": C,
        "A": A,
        "B": B,
        "ua": ua,
        "ub": ub,
        "P": P,
        "Q": Q,
        "Pt": Pt,
        "Qt": Qt,
        "Ct": Ct,
        "target": target,
        "k": k,
        "ip": ip,
        "ni": ni,
        "n": n,
        "sigma": sigma,
        "fxx": fxx,
        "fxy": fxy,
        "fyy": fyy,
        # Optional: expose coordinates if needed
        "p": p,
    }
    return data


# for i in [0.7,0.6,0.4,0.3,0.25,0.2,0.175,0.15,0.125,0.1]:
#     print("rate =", i)
#     print(OptimalControl_data(rate=i)['ni'])
#     Hyy = OptimalControl_data(rate=i)['fyy']
#     A = Hyy.toarray() if sparse.issparse(Hyy) else np.asarray(Hyy)
#     is_sym = np.allclose(A, A.T, atol=1e-10, rtol=1e-10)
#     is_spd = False
#     if is_sym:
#         try:
#             np.linalg.cholesky(A)
#             is_spd = True
#         except np.linalg.LinAlgError:
#             is_spd = False
#     lam_min = float(np.linalg.eigvalsh(A).min())
#     print(f"H_f_yy SPD check -> shape={A.shape}, symmetric={is_sym}, SPD={is_spd}, lambda_min={lam_min:.6e}")



def OptimalControl_06(x, y, keyf, keyxy=None, keyG: str=None):
    """
    Python translation of OptimalControl(x, y, keyf, keyxy, data).
    - x: array-like shape (2,)
    - y: array-like shape (2*ni,)
    - keyf in {'F','G','f','g'}
    - keyxy: None for function value, or one of {'x','y','xx','xy','yy','yxx','yxy','yyy'}
    """
    # assert data is not None, "data must be provided; call OptimalControl_data(rate) first."
    data = OptimalControl_data(rate=rate)  # default rate; in practice, data should be precomputed and passed in

    x = np.asarray(x).reshape(-1)
    y = np.asarray(y).reshape(-1)

    ip = data['ip']
    ni = data['ni']
    n = data['n']
    ni2 = 2 * ni
    ni4 = 4 * ni

    # Convenience handles
    C = data['C']
    W = data['W']
    U = data['U']
    P = data['P']
    Q = data['Q']
    A = data['A']
    B = data['B']
    sigma = data['sigma']

    # d = C*y1 - P*x ; e = y2 - Q*x
    y1 = y[:ni]
    y2 = y[ni:ni2]
    

    if keyxy is None:
        if keyf == 'F':
            yy = np.zeros(n)
            yy[ip] = y1
            v = yy - data['target']
            val = 0.5 * float(v @ (data['M_full'] @ v)) - float(x @ data['k'])
            return val
        elif keyf == 'G':
            if keyG == None:
                return np.array([x[0] + x[1] - 1.0, -x[0], -x[1]])
            elif keyG == 'general':
                return np.array([x[0] + x[1] - 1.0]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([[0.0, np.inf],
                                 [0.0, np.inf]])
        elif keyf == 'f':
            d = (C @ y1) - (P @ x)
            e = y2 - (Q @ x if Q.shape[0] else 0.0)
            val = 0.5 * (float(d @ (W @ d)) + sigma * float(e @ (U @ e)))
            return val
        elif keyf == 'g':
            eq = (A @ y1) - (B @ y2)
            return np.concatenate([y2 - data['ub'],
                                   data['ua'] - y2,
                                   eq,
                                   -eq])
        else:
            raise ValueError("Unsupported keyf.")
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -data['k']
            elif keyxy == 'y':
                yy = np.zeros(n)
                yy[ip] = y1
                v = yy - data['target']
                # gradient w.r.t. y: [M_full(ip,:) * v ; zeros]
                gy1 = data['M_full'][ip, :] @ v
                gy2 = np.zeros(ni)
                return np.concatenate([gy1, gy2])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return sparse.csr_matrix((ni2, 2))
            elif keyxy == 'yy':
                # block: [M_full(ip,ip), 0; 0, 0]
                return sparse.bmat([[data['M_full'][ip, :][:, ip], sparse.csr_matrix((ni, ni))],
                                [sparse.csr_matrix((ni, ni)), sparse.csr_matrix((ni, ni))]], format='csr')
            else:
                return None
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[1.0, 1.0],
                                 [-1.0, 0.0],
                                 [0.0, -1.0]])
            elif keyxy == 'y':
                return sparse.csr_matrix((3, ni2))
            else:
                return None
        elif keyf == 'f':
            d = (C @ y1) - (P @ x)
            e = y2 - (Q @ x if Q.shape[0] else 0.0)
            if keyxy == 'x':
                gx = -(P.T @ (W @ d)) - sigma * ((Q.T @ (U @ e)).toarray().ravel() if Q.nnz else 0.0)
                return gx
            elif keyxy == 'y':
                gy1 = W @ d
                gy2 = sigma * (U @ e)
                return np.concatenate([gy1, gy2])
            elif keyxy == 'xx':
                return data['fxx']
            elif keyxy == 'xy':
                return data['fxy']
            elif keyxy == 'yy':
                return data['fyy']
            else:
                return None
        elif keyf == 'g':
            if keyxy == 'x':
                return sparse.csr_matrix((ni4, 2))
            elif keyxy == 'y':
                Z = sparse.csr_matrix((ni, ni))
                I = sparse.eye(ni, format='csr')
                top = sparse.hstack([Z, I], format='csr')
                second = sparse.hstack([Z, -I], format='csr')
                third = sparse.hstack([A, -B], format='csr')
                fourth = sparse.hstack([-A, B], format='csr')
                return sparse.vstack([top, second, third, fourth], format='csr')
            else:
                return None
        else:
            raise ValueError("Unsupported keyf.")
