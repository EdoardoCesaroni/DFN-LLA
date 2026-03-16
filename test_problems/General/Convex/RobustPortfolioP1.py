import numpy as np
from scipy.sparse import csr_matrix

def RobustPortfolioP1(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the RobustPortfolioP1 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [N+1, N, N+3, N+1]
    """
    
    # Canonical dimension (metadata query must not depend on dummy y)
    if keyf == 'dim':
        _N = len(y) if isinstance(y, np.ndarray) and y.size > 1 else 10
        return np.array([_N + 1, _N, _N + 3, _N + 1])

    if type(y) is not np.ndarray:
        N = 10
    else:
        N = len(y)
    
    d = 2  # d >= 1

    if keyxy is None:
        if keyf == 'F':
            return -x[-1]
        elif keyf == 'G':
            if keyG is None:
                return np.vstack([
                    x[-1] - np.dot(y, x[:N]),
                    (-x[:N]).reshape(-1, 1),
                    np.sum(x[:N]) - 1,
                    1 - np.sum(x[:N])
                ]).reshape(-1, 1)
            elif keyG == 'general':
                return np.vstack([
                    x[-1] - np.dot(y, x[:N]),
                    (-x[:N]).reshape(-1, 1),
                    np.sum(x[:N]) - 1,
                    1 - np.sum(x[:N])
                ]).reshape(-1, 1)
            elif keyG == 'box':
                return np.vstack([np.hstack((np.zeros((N,1)),np.ones((N,1))*(np.inf))),[-np.inf,np.inf]]) 
            

        elif keyf == 'f':
            return np.dot(y, x[:N]) - x[-1]
        elif keyf == 'g':
            I = np.arange(1, N + 1)
            si = ((0.05 / 3 / N) * np.sqrt(2 * N * (N + 1) * I))**d
            yi = 1.15 + (0.05 / N) * I
            return np.hstack([
                np.sum((np.abs(y - yi))**d / si) - 1.5**d,
                -y
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.hstack([np.zeros(N), -1])
            elif keyxy == 'y':
                return np.zeros(N)
            elif keyxy == 'xx':
                return csr_matrix((N + 1, N + 1))
            elif keyxy == 'xy':
                return csr_matrix((N, N + 1))
            elif keyxy == 'yy':
                return csr_matrix((N, N))
        elif keyf == 'G':
            if keyxy == 'x':
                return csr_matrix(np.vstack([
                    np.hstack([-y, 1]),
                    np.hstack([-np.eye(N), np.zeros((N, 1))]),
                    np.hstack([np.ones((1, N)), 0]),
                    np.hstack([-np.ones((1, N)), 0])
                ]))
            elif keyxy == 'y':
                return csr_matrix(np.vstack([
                    -x[:N],
                    np.zeros((N + 2, N))
                ]))
            elif keyxy == 'xx':
                return csr_matrix((N + 3) * (N + 1), N + 1)
            elif keyxy == 'xy':
                return csr_matrix(np.vstack([
                    -np.eye(N),
                    np.zeros((N + 2) * N, N + 1)
                ]))
            elif keyxy == 'yy':
                return csr_matrix((N + 3) * N, N)
        elif keyf == 'f':
            if keyxy == 'x':
                return np.hstack([y, -1])
            elif keyxy == 'y':
                return x[:N]
            elif keyxy == 'xx':
                return csr_matrix((N + 1, N + 1))
            elif keyxy == 'xy':
                return csr_matrix(np.hstack([np.eye(N), np.zeros((N, 1))]))
            elif keyxy == 'yy':
                return csr_matrix((N, N))
            elif keyxy in ['yxx', 'yxy', 'yyy']:
                return None
        elif keyf == 'g':
            if keyxy == 'x':
                return csr_matrix((N + 1, N + 1))
            elif keyxy == 'y':
                I = np.arange(1, N + 1)
                si = ((0.05 / 3 / N) * np.sqrt(2 * N * (N + 1) * I))**d
                yi = 1.15 + (0.05 / N) * I
                return csr_matrix(np.vstack([
                    d * (np.abs(y - yi))**(d - 1) * np.sign(y - yi) / si,
                    -np.eye(N)
                ]))
            elif keyxy == 'xx':
                return csr_matrix((N + 1) * (N + 1), N + 1)
            elif keyxy == 'xy':
                return csr_matrix((N + 1) * N, N + 1)
            elif keyxy == 'yy':
                I = np.arange(1, N + 1)
                si = ((0.05 / 3 / N) * np.sqrt(2 * N * (N + 1) * I))**d
                yi = 1.15 + (0.05 / N) * I
                return csr_matrix(np.diag(d * (d - 1) * (np.abs(y - yi))**(d - 2) / si))


