import numpy as np

def NieWangYe2017Ex54(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the NieWangYe2017Ex54 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [4, 4, 3, 2]
    """
    if keyf == 'dim':
        return np.array([4, 4, 3, 2])

    if keyxy is None:
        if keyf == 'F':
            return x[0]**2 * y[0] + x[1] * y[1] + x[2] * y[2]**2 + x[3] * y[3]**2
        elif keyf == 'G':
            if keyG is None:
                return np.vstack((
                np.array([np.dot(x, x) - 1]),
                np.array([y[0] * y[1] - x[0]]),
                np.array([y[2] * y[3] - x[2]**2])
                )).reshape(-1,1)
            elif keyG == 'general': 
                return np.vstack((
                np.array([np.dot(x, x) - 1]),
                np.array([y[0] * y[1] - x[0]]),
                np.array([y[2] * y[3] - x[2]**2])
                )).reshape(-1,1)
            elif keyG == 'box':
                return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return y[0]**2 - y[1] * (x[0] + x[1]) - (y[2] + y[3]) * (x[2] + x[3])
        elif keyf == 'g':
            return np.vstack((
                np.array([np.dot(y, y) - 1]),
                np.array([np.dot(y, y) - y[0]**2 - y[0]])
            ))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([2 * x[0] * y[0], y[1], y[2]**2, y[3]**2]).reshape(4, 1)
            elif keyxy == 'y':
                return np.array([x[0]**2, x[1], 2 * x[2] * y[2], 2 * x[3] * y[3]]).reshape(4, 1)
            elif keyxy == 'xx':
                w = np.zeros((4, 4))
                w[0, 0] = 2 * y[0]
                return w
            elif keyxy == 'xy':
                return np.diag([2 * x[0], 1, 2 * y[2], 2 * y[3]])
            elif keyxy == 'yy':
                w = np.zeros((4, 4))
                w[2, 2] = 2 * x[2]
                w[3, 3] = 2 * x[3]
                return w
        elif keyf == 'G':
            if keyxy == 'x':
                return np.vstack((
                    2 * x.reshape(1, -1),
                    np.array([-1, 0, 0, 0]),
                    np.array([0, 0, -2 * x[2], 0])
                ))
            elif keyxy == 'y':
                return np.array([
                    [0, 0, 0, 0],
                    [y[1], y[0], 0, 0],
                    [0, 0, y[3], y[2]]
                ])
            elif keyxy == 'xx':
                w = np.zeros((10, 4))
                w[:4, :4] = 2 * np.eye(4)
                w[8, 2] = -2
                return w
            elif keyxy == 'xy':
                return np.zeros((12, 4))
            elif keyxy == 'yy':
                return np.vstack((
                    np.zeros((4, 4)),
                    np.array([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]),
                    np.zeros((4, 4)),
                    np.array([[0, 0, 0, 1], [0, 0, 1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
                ))
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([-y[1], -y[1], -(y[2] + y[3]), -(y[2] + y[3])]).reshape(4, 1)
            elif keyxy == 'y':
                return np.array([2 * y[0], -(x[0] + x[1]), -(x[2] + x[3]), -(x[2] + x[3])]).reshape(4, 1)
            elif keyxy == 'xx':
                return np.zeros((4, 4))
            elif keyxy == 'xy':
                return np.array([
                    [0, 0, 0, 0],
                    [-1, -1, 0, 0],
                    [0, 0, -1, -1],
                    [0, 0, -1, -1]
                ])
            elif keyxy == 'yy':
                w = np.zeros((4, 4))
                w[0, 0] = 2
                return w
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((2, 4))
            elif keyxy == 'y':
                return np.vstack((
                    2 * y.reshape(1, -1),
                    np.array([-1, 2 * y[1], 2 * y[2], 2 * y[3]])
                ))
            elif keyxy == 'xx':
                return np.zeros((8, 4))
            elif keyxy == 'xy':
                return np.zeros((8, 4))
            elif keyxy == 'yy':
                return np.vstack((
                    2 * np.eye(4),
                    np.diag([0, 2, 2, 2])
                ))

