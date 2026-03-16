import numpy as np

def NieWangYe2017Ex61(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the NieWangYe2017Ex61 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [2, 2, 5, 1]
    """
    if keyf == 'dim':
        return np.array([2, 2, 5, 1])
    
    if keyxy is None:
        if keyf == 'F':
            return y[0]**3 * (x[0]**2 - 3 * x[0] * x[1]) - y[0]**2 * y[1] + y[1] * x[1]**3
        elif keyf == 'G':
            if keyG == None:
                return np.vstack((
                    x.reshape(-1, 1) - 1,
                    -x.reshape(-1, 1) - 1,
                    np.array([[-y[1] - y[0] * (1 - x[0]**2)]])
                ))
            
            elif keyG == 'general':
                return np.array([[-y[1] - y[0] * (1 - x[0]**2)]]).reshape(-1,1)

            elif keyG == 'box':
                return np.hstack((np.ones((len(x),1))*(-1),np.ones((len(x),1))))
            
        elif keyf == 'f':
            return y[0] * y[1]**2 - y[1]**3 - y[0]**2 * (x[1] - x[0]**2)
        elif keyf == 'g':
            return np.array(np.dot(y, y) - 1).reshape(-1,1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([
                    [y[0]**3 * (2 * x[0] - 3 * x[1])],
                    [-3 * y[0]**3 * x[0] + 3 * y[1] * x[1]**2]
                ])
            elif keyxy == 'y':
                return np.array([
                    [3 * y[0]**2 * (x[0]**2 - 3 * x[0] * x[1]) - 2 * y[0] * y[1]],
                    [-y[0]**2 + x[1]**3]
                ])
            elif keyxy == 'xx':
                return np.array([
                    [2 * y[0]**3, -3 * y[0]**3],
                    [-3 * y[0]**3, 6 * y[1] * x[1]]
                ])
            elif keyxy == 'xy':
                return np.array([
                    [3 * y[0]**2 * (2 * x[0] - 3 * x[1]), -9 * y[0]**2 * x[0]],
                    [0, 3 * x[1]**2]
                ])
            elif keyxy == 'yy':
                return np.array([
                    [6 * y[0] * (x[0]**2 - 3 * x[0] * x[1]) - 2 * y[1], -2 * y[0]],
                    [-2 * y[0], 0]
                ])
        elif keyf == 'G':
            if keyxy == 'x':
                return np.vstack((
                    np.eye(2),
                    -np.eye(2),
                    np.array([[2 * y[0] * x[0], 0]])
                ))
            elif keyxy == 'y':
                return np.vstack((
                    np.zeros((4, 2)),
                    np.array([[-(1 - x[0]**2), -1]])
                ))
            elif keyxy == 'xx':
                w = np.zeros((10, 2))
                w[8, 0] = 2 * y[0]
                return w
            elif keyxy == 'xy':
                w = np.zeros((10, 2))
                w[8, 0] = 2 * x[0]
                return w
            elif keyxy == 'yy':
                return np.zeros((10, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([
                    [2 * y[0]**2 * x[0]],
                    [-y[0]**2]
                ])
            elif keyxy == 'y':
                return np.array([
                    [y[1]**2 - 2 * y[0] * (x[1] - x[0]**2)],
                    [2 * y[0] * y[1] - 3 * y[1]**2]
                ])
            elif keyxy == 'xx':
                return np.array([
                    [2 * y[0]**2, 0],
                    [0, 0]
                ])
            elif keyxy == 'xy':
                return np.array([
                    [4 * y[0] * x[0], -2 * y[0]],
                    [0, 0]
                ])
            elif keyxy == 'yy':
                return np.array([
                    [-2 * (x[1] - x[0]**2), 2 * y[1]],
                    [2 * y[1], 2 * y[0] - 6 * y[1]]
                ])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return 2 * y.reshape(1, -1)
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return 2 * np.eye(2)


