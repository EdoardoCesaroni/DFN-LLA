import numpy as np

def DesignCentringP4(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the DesignCentringP4 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [4, 6, 3, 12]
    """
    if keyf == 'dim':
        return [4, 6, 3, 12]
    
    if keyxy is None:
        if keyf == 'F':
            return -(x[0] - x[2]) * (x[1] - x[3])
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
            A = np.vstack([np.eye(2), np.eye(2), np.eye(2)])
            return np.vstack([
                y - np.dot(A, x[:2]),
                -y + np.dot(A, x[2:4])
            ]).reshape(-1,1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([
                    x[3] - x[1],
                    x[2] - x[0],
                    x[1] - x[3],
                    x[0] - x[2]
                ])
            elif keyxy == 'y':
                return np.zeros(6)
            elif keyxy == 'xx':
                return np.array([
                    [0, -1, 0, 1],
                    [-1, 0, 1, 0],
                    [0, 1, 0, -1],
                    [1, 0, -1, 0]
                ])
            elif keyxy == 'xy':
                return np.zeros((6, 4))
            elif keyxy == 'yy':
                return np.zeros((6, 6))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.zeros((3, 4))
            elif keyxy == 'y':
                return np.array([
                    [-1, -2 * y[1], 0, 0, 0, 0],
                    [0, 0, 1 / 4, 1, 0, 0],
                    [0, 0, 0, 0, 0, -1]
                ])
            elif keyxy == 'xx':
                return np.zeros((12, 4))
            elif keyxy == 'xy':
                return np.zeros((18, 4))
            elif keyxy == 'yy':
                w = np.zeros((18, 6))
                w[1, 1] = -2
                return w
        elif keyf == 'f':
            if keyxy == 'x':
                return np.zeros(4)
            elif keyxy == 'y':
                return np.array([1, 2 * y[1], -1 / 4, -1, 0, 1])
            elif keyxy == 'xx':
                return np.zeros((4, 4))
            elif keyxy == 'xy':
                return np.zeros((6, 4))
            elif keyxy == 'yy':
                w = np.zeros((6, 6))
                w[1, 1] = 2
                return w
        elif keyf == 'g':
            if keyxy == 'x':
                A = np.eye(2)
                return np.vstack([
                    -A, np.zeros((6, 2)),
                    np.zeros((6, 2)), A
                ])
            elif keyxy == 'y':
                return np.vstack([np.eye(6), -np.eye(6)])
            elif keyxy == 'xx':
                return np.zeros((48, 4))
            elif keyxy == 'xy':
                return np.zeros((72, 4))
            elif keyxy == 'yy':
                return np.zeros((72, 6))



