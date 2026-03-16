import numpy as np

def NieWangYe2017Ex52(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the NieWangYe2017Ex52 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [2, 3, 5, 2]
    """
    if keyf == 'dim':
        return [2, 3, 5, 2]
    
    if keyxy is None:
        if keyf == 'F':
            return np.dot(x, np.array([y[0], y[1]])) + np.prod(x) * np.prod(y)
        elif keyf == 'G':
            if keyG == None:
                return np.vstack((-x.reshape(-1, 1) - 1, x.reshape(-1, 1) - 1, np.array([y[0] * y[1] - x[0]**2])))
            
            elif keyG == 'general':
                return  np.array([y[0] * y[1] - x[0]**2]).reshape(-1,1)
                
            elif keyG == 'box':
                return np.hstack((np.ones((len(x),1))*(-1),np.ones((len(x),1))))
        elif keyf == 'f':
            return x[0] * (y[0]**2) + (x[1]**2) * y[1] * y[2] - y[0] * (y[2]**2)
        elif keyf == 'g':
            return np.array([1 - np.dot(y, y), np.dot(y, y) - 2]).reshape(2, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([y[0] + x[1] * np.prod(y), y[1] + x[0] * np.prod(y)]).reshape(2, 1)
            elif keyxy == 'y':
                return np.vstack((
                    np.array([x[0], x[1], 0]).reshape(3, 1),
                    np.prod(x) * np.array([y[1] * y[2], y[0] * y[2], y[0] * y[1]]).reshape(3, 1)
                ))
            elif keyxy == 'xx':
                return np.array([[0, np.prod(y)], [np.prod(y), 0]])
            elif keyxy == 'xy':
                return np.array([
                    [1 + x[1] * y[1] * y[2], x[0] * y[1] * y[2]],
                    [x[1] * y[0] * y[2], 1 + x[0] * y[0] * y[2]],
                    [x[1] * y[0] * y[1], x[0] * y[0] * y[1]]
                ])
            elif keyxy == 'yy':
                return np.prod(x) * np.array([
                    [0, y[2], y[1]],
                    [y[2], 0, y[0]],
                    [y[1], y[0], 0]
                ])
        elif keyf == 'G':
            if keyxy == 'x':
                return np.vstack((-np.eye(2), np.eye(2), np.array([[-2 * x[0], 0]])))
            elif keyxy == 'y':
                return np.vstack((np.zeros((4, 3)), np.array([[y[1], y[0], 0]])))
            elif keyxy == 'xx':
                w = np.zeros((10, 2))
                w[8, 0] = -2
                return w
            elif keyxy == 'xy':
                return np.zeros((15, 2))
            elif keyxy == 'yy':
                return np.vstack((
                    np.zeros((12, 3)),
                    np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
                ))
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([y[0]**2, 2 * x[1] * y[1] * y[2]]).reshape(2, 1)
            elif keyxy == 'y':
                return np.array([
                    2 * x[0] * y[0] - y[2]**2,
                    (x[1]**2) * y[2],
                    (x[1]**2) * y[1] - 2 * y[0] * y[2]
                ]).reshape(3, 1)
            elif keyxy == 'xx':
                return np.array([[0, 0], [0, 2 * y[1] * y[2]]])
            elif keyxy == 'xy':
                return np.array([
                    [2 * y[0], 0],
                    [0, 2 * x[1] * y[2]],
                    [0, 2 * x[1] * y[1]]
                ])
            elif keyxy == 'yy':
                return np.array([
                    [2 * x[0], 0, -2 * y[2]],
                    [0, 0, x[1]**2],
                    [-2 * y[2], x[1]**2, -2 * y[0]]
                ])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((2, 2))
            elif keyxy == 'y':
                return np.vstack((-2 * np.array([y]), 2 * np.array([y])))
            elif keyxy == 'xx':
                return np.zeros((4, 2))
            elif keyxy == 'xy':
                return np.zeros((6, 2))
            elif keyxy == 'yy':
                return np.vstack((-2 * np.eye(3), 2 * np.eye(3)))

