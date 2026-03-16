import numpy as np

def DesignCentringP1(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the DesignCentringP1 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [3, 6, 3, 3]
    """
    if keyf == 'dim':
        return np.array([3, 6, 3, 3])

    if keyxy is None:
        if keyf == 'F':
            return -np.pi * x[2]**3
        elif keyf == 'G':
            if keyG is None:
                return np.array([-y[0] - y[1]**2, y[2] / 4 + y[3] - 3 / 4, -y[5] - 1]).reshape(-1, 1)
            elif keyG == 'general':
                return np.array([-y[0] - y[1]**2, y[2] / 4 + y[3] - 3 / 4, -y[5] - 1]).reshape(-1, 1)
            elif keyG == 'box':
                return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))

        elif keyf == 'f':
            return y[0] + y[1]**2 - y[2] / 4 - y[3] + y[5]
        elif keyf == 'g':
            return np.array([
                (y[0] - x[0])**2 + (y[1] - x[1])**2 - x[2]**2,
                (y[2] - x[0])**2 + (y[3] - x[1])**2 - x[2]**2,
                (y[4] - x[0])**2 + (y[5] - x[1])**2 - x[2]**2
            ]).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([0, 0, -3 * np.pi * x[2]**2])
            elif keyxy == 'y':
                return np.zeros(6)
            elif keyxy == 'xx':
                w = np.zeros((3, 3))
                w[2, 2] = -6 * np.pi * x[2]
                return w
            elif keyxy == 'xy':
                return np.zeros((6, 3))
            elif keyxy == 'yy':
                return np.zeros((6, 6))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.zeros((3, 3))
            elif keyxy == 'y':
                return np.array([
                    [-1, -2 * y[1], 0, 0, 0, 0],
                    [0, 0, 1 / 4, 1, 0, 0],
                    [0, 0, 0, 0, 0, -1]
                ])
            elif keyxy == 'xx':
                return np.zeros((9, 3))
            elif keyxy == 'xy':
                return np.zeros((18, 3))
            elif keyxy == 'yy':
                w = np.zeros((18, 6))
                w[1, 1] = -2
                return w
        elif keyf == 'f':
            if keyxy == 'x':
                return np.zeros(3)
            elif keyxy == 'y':
                return np.array([1, 2 * y[1], -1 / 4, -1, 0, 1])
            elif keyxy == 'xx':
                return np.zeros((3, 3))
            elif keyxy == 'xy':
                return np.zeros((6, 3))
            elif keyxy == 'yy':
                w = np.zeros((6, 6))
                w[1, 1] = 2
                return w
        elif keyf == 'g':
            if keyxy == 'x':
                return 2 * np.array([
                    [x[0] - y[0], x[1] - y[1], -x[2]],
                    [x[0] - y[2], x[1] - y[3], -x[2]],
                    [x[0] - y[4], x[1] - y[5], -x[2]]
                ])
            elif keyxy == 'y':
                return 2 * np.array([
                    [y[0] - x[0], y[1] - x[1], 0, 0, 0, 0],
                    [0, 0, y[2] - x[0], y[3] - x[1], 0, 0],
                    [0, 0, 0, 0, y[4] - x[0], y[5] - x[1]]
                ])
            elif keyxy == 'xx':
                return np.vstack([np.diag([2, 2, -2])] * 3)
            elif keyxy == 'xy':
                return np.vstack([
                    np.diag([-2, -2, 0]), np.zeros((5, 3)),
                    np.diag([-2, -2, 0]), np.zeros((5, 3)),
                    [-2, 0, 0], [0, -2, 0]
                ])
            elif keyxy == 'yy':
                w = np.zeros((18, 6))
                w[0, 0] = 2
                w[1, 1] = 2
                w[8, 2] = 2
                w[9, 3] = 2
                w[16, 4] = 2
                w[17, 5] = 2
                return w



