import numpy as np

def NieWangYe2017Ex58(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the NieWangYe2017Ex58 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [4, 4, 3, 2]
    """
    if keyf == 'dim':
        return np.array([4, 4, 3, 2])
    
    if keyxy is None:
        if keyf == 'F':
            return np.sum(x) * np.sum(y)
        elif keyf == 'G':
            if keyG is None:
                return np.vstack((
                np.array([np.dot(x, x) - 1]),
                np.array([y[2]**2 - x[3]]),
                np.array([y[1] * y[3] - x[0]])
                    )).reshape(-1, 1)
            elif keyG == 'general':
                return np.vstack((
                np.array([np.dot(x, x) - 1]),
                np.array([y[2]**2 - x[3]]),
                np.array([y[1] * y[3] - x[0]])
                    )).reshape(-1, 1)
            elif keyG == 'box':
                return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
           
        elif keyf == 'f':
            return x[0] * y[0] + x[1] * y[1] + 0.1 * y[2] + 0.5 * y[3] - y[2] * y[3]
        elif keyf == 'g':
            return np.vstack((
                np.array([np.dot([1, 2, 3, 4], y**2) - x[0]**2 - x[2]**2 - x[1] - x[3]]),
                np.array([y[1] * y[2] - y[0] * y[3]])
            ))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.sum(y) * np.ones((4, 1))
            elif keyxy == 'y':
                return np.sum(x) * np.ones((4, 1))
            elif keyxy == 'xx':
                return np.zeros((4, 4))
            elif keyxy == 'xy':
                return np.ones((4, 4))
            elif keyxy == 'yy':
                return np.zeros((4, 4))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.vstack((
                    2 * x.reshape(1, -1),
                    np.array([[0, 0, 0, -1]]),
                    np.array([[-1, 0, 0, 0]])
                ))
            elif keyxy == 'y':
                return np.array([
                    [0, 0, 0, 0],
                    [0, 0, 2 * y[2], 0],
                    [0, y[3], 0, y[1]]
                ])
            elif keyxy == 'xx':
                return np.vstack((
                    2 * np.eye(4),
                    np.zeros((8, 4))
                ))
            elif keyxy == 'xy':
                return np.zeros((12, 4))
            elif keyxy == 'yy':
                return np.vstack((
                    np.zeros((6, 4)),
                    np.array([[0, 0, 2, 0]]),
                    np.zeros((2, 4)),
                    np.array([[0, 0, 0, 1], [0, 1, 0, 0]])
                ))
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([y[0], y[1], 0, 0]).reshape(4, 1)
            elif keyxy == 'y':
                return np.array([x[0], x[1], 0.1 - y[3], 0.5 - y[2]]).reshape(4, 1)
            elif keyxy == 'xx':
                return np.zeros((4, 4))
            elif keyxy == 'xy':
                return np.array([
                    [1, 0, 0, 0],
                    [0, 1, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, 0]
                ])
            elif keyxy == 'yy':
                return np.array([
                    [0, 0, 0, 0],
                    [0, 0, 0, 0],
                    [0, 0, 0, -1],
                    [0, 0, -1, 0]
                ])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([
                    [-2 * x[0], -1, -2 * x[2], -1],
                    [0, 0, 0, 0]
                ])
            elif keyxy == 'y':
                return np.array([
                    [2 * y[0], 4 * y[1], 6 * y[2], 8 * y[3]],
                    [-y[3], y[2], y[1], -y[0]]
                ])
            elif keyxy == 'xx':
                return np.vstack((
                    np.array([[-2, 0, 0, 0], [0, 0, 0, 0], [0, 0, -2, 0]]),
                    np.zeros((5, 4))
                ))
            elif keyxy == 'xy':
                return np.zeros((8, 4))
            elif keyxy == 'yy':
                return np.vstack((
                    np.diag([2, 4, 6, 8]),
                    np.array([[0, 0, 0, -1], [0, 0, 1, 0], [0, 1, 0, 0], [-1, 0, 0, 0]])
                ))


