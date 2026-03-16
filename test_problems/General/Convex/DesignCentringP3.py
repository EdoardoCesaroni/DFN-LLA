import numpy as np

def DesignCentringP3(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the DesignCentringP3 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [6, 6, 3, 3]
    """
    if keyf == 'dim':
        return np.array([6, 6, 3, 3])
    
    if keyxy is None:
        if keyf == 'F':
            return -np.pi * abs(x[2] * x[5] - x[3] * x[4])
        elif keyf == 'G':
            if keyG is None:
                return np.array([
                -y[0] - y[1]**2,
                y[2] / 4 + y[3] - 3 / 4,
                -y[5] - 1
                    ]).reshape(-1,1)
            elif keyG == 'general':
                return np.array([
                -y[0] - y[1]**2,
                y[2] / 4 + y[3] - 3 / 4,
                -y[5] - 1
                    ]).reshape(-1,1)
            elif keyG == 'box':
                return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return y[0] + y[1]**2 - y[2] / 4 - y[3] + y[5]
        elif keyf == 'g':
            z = np.array([x[0], x[1]])
            try:
                A = np.linalg.inv(np.array([
                    [x[2], x[3]],
                    [x[4], x[5]]
                ]) @ np.array([
                    [x[2], x[4]],
                    [x[3], x[5]]
                ], dtype = np.double))
            except np.linalg.LinAlgError:
                # Handle singular matrix case
                return np.array([np.inf, np.inf, np.inf]).reshape(-1,1)
            
            return np.array([
                (np.array([y[0], y[1]]) - z).T @ A @ (np.array([y[0], y[1]]) - z) - 1,
                (np.array([y[2], y[3]]) - z).T @ A @ (np.array([y[2], y[3]]) - z) - 1,
                (np.array([y[4], y[5]]) - z).T @ A @ (np.array([y[4], y[5]]) - z) - 1
            ]).reshape(-1,1)
    else:
        if keyf == 'F':
            t = x[2] * x[5] - x[3] * x[4]
            st = np.sign(t)
            if keyxy == 'x':
                return np.pi * st * np.array([0, 0, -x[5], x[4], x[3], -x[2]])
            elif keyxy == 'y':
                return np.zeros(6)
            elif keyxy == 'xx':
                return np.zeros((6, 6))
            elif keyxy == 'yy':
                return np.zeros((6, 6))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.zeros((3, 6))
            elif keyxy == 'y':
                return np.array([
                    [-1, -2 * y[1], 0, 0, 0, 0],
                    [0, 0, 1 / 4, 1, 0, 0],
                    [0, 0, 0, 0, 0, -1]
                ])
            elif keyxy == 'xx':
                return np.zeros((18, 6))
            elif keyxy == 'xy':
                return np.zeros((18, 6))
            elif keyxy == 'yy':
                w = np.zeros((18, 6))
                w[1, 1] = -2
                return w
        elif keyf == 'f':
            if keyxy == 'x':
                return np.zeros(6)
            elif keyxy == 'y':
                return np.array([1, 2 * y[1], -1 / 4, -1, 0, 1])
            elif keyxy == 'xx':
                return np.zeros((6, 6))
            elif keyxy == 'xy':
                return np.zeros((6, 6))
            elif keyxy == 'yy':
                w = np.zeros((6, 6))
                w[1, 1] = 2
                return w



