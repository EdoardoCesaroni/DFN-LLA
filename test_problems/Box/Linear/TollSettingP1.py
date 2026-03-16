import numpy as np

def TollSettingP1(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all components defining the TollSettingP1 problem
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [3 8 3 18]
    """

    if keyf == 'dim':
        return [3, 8, 3, 18]

    if keyxy is None:
        if keyf == 'F':
            # scalar
            return -np.dot([y[2], y[3], y[7]], x)
        elif keyf == 'G':
            # vector of shape (3, 1)
            return np.hstack((np.zeros((len(x),1)),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            coeffs = np.array([2, 6, 5 + x[0], x[1], 4, 2, 6, x[2]], dtype=np.double)
            return np.dot(coeffs, y)
        elif keyf == 'g':
            A = np.array([
                [1, 1, 1, 0, 0, 0, 0, 0],
                [-1, 0, 0, 1, 1, 0, 0, 0],
                [0, -1, 0, -1, 0, 1, 1, 0],
                [0, 0, 0, 0, -1, -1, 0, 1],
                [0, 0, 1, 0, 0, 0, 1, 1]
            ], dtype=np.double)
            g1 = A @ y + np.array([-1, 0, 0, 0, -1], dtype=np.double)
            g2 = -A @ y + np.array([1, 0, 0, 0, 1], dtype=np.double)
            g3 = -y
            return np.concatenate([g1, g2, g3]).reshape((18, 1))

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -np.array([y[2], y[3], y[7]])
            elif keyxy == 'y':
                return np.array([0, 0, x[0], x[1], 0, 0, 0, x[2]])
            elif keyxy == 'xx':
                return np.zeros((3, 3))
            elif keyxy == 'xy':
                return np.array([
                    [0, 0, 0],
                    [0, 0, 0],
                    [1, 0, 0],
                    [0, 1, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 1]
                ])
            elif keyxy == 'yy':
                return np.zeros((8, 8))

        elif keyf == 'G':
            if keyxy == 'x':
                return -np.eye(3)
            elif keyxy == 'y':
                return np.zeros((3, 8))
            elif keyxy in ['xx', 'xy']:
                return np.zeros((3 * 3, 3))
            elif keyxy == 'yy':
                return np.zeros((3 * 8, 8))

        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([y[2], y[3], y[7]])
            elif keyxy == 'y':
                return np.array([2, 6, 5 + x[0], x[1], 4, 2, 6, x[2]])
            elif keyxy == 'xx':
                return np.zeros((3, 3))
            elif keyxy == 'xy':
                return np.array([
                    [0, 0, 0],
                    [0, 0, 0],
                    [1, 0, 0],
                    [0, 1, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 0],
                    [0, 0, 1]
                ])
            elif keyxy == 'yy':
                return np.zeros((8, 8))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((18, 3))
            elif keyxy == 'y':
                A = np.array([
                    [1, 1, 1, 0, 0, 0, 0, 0],
                    [-1, 0, 0, 1, 1, 0, 0, 0],
                    [0, -1, 0, -1, 0, 1, 1, 0],
                    [0, 0, 0, 0, -1, -1, 0, 1],
                    [0, 0, 1, 0, 0, 0, 1, 1]
                ])
                return np.vstack([
                    A,
                    -A,
                    -np.eye(8)
                ])
            elif keyxy in ['xx', 'xy']:
                return np.zeros((18 * 3, 3))
            elif keyxy == 'yy':
                return np.zeros((18 * 8, 8))

