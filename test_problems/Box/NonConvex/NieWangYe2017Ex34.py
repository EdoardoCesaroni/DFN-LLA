import numpy as np

def NieWangYe2017Ex34(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the NieWangYe2017Ex34 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 2, 2, 2]
    """
    if keyf == 'dim':
        return [1, 2, 2, 2]

    if keyxy is None:
        if keyf == 'F':
            return x + np.sum(y)
        elif keyf == 'G':
            return np.array([[2,3]])
        elif keyf == 'f':
            return x * np.sum(y)
        elif keyf == 'g':
            return np.array([
                -y[0]**2 + y[1]**2 + (y[0]**2 + y[1]**2)**2,
                -y[0]
            ]).reshape(2, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return np.array([1, 1]).reshape(2, 1)
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1]).reshape(2, 1)
            elif keyxy == 'y':
                return np.zeros((2, 2))
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((4, 1))
            elif keyxy == 'yy':
                return np.zeros((4, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return np.sum(y)
            elif keyxy == 'y':
                return np.array([x, x]).reshape(2, 1)
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([1, 1]).reshape(2, 1)
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0]).reshape(2, 1)
            elif keyxy == 'y':
                return np.array([
                    [-2 * y[0] + 4 * (y[0]**3 + y[0] * y[1]**2), 2 * y[1] + 4 * (y[1]**3 + y[1] * y[0]**2)],
                    [-1, 0]
                ])
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((4, 1))
            elif keyxy == 'yy':
                return np.array([
                    [-2 + 4 * (3 * y[0]**2 + y[1]**2), 8 * y[1] * y[0]],
                    [8 * y[1] * y[0], 2 + 4 * (3 * y[1]**2 + y[0]**2)],
                    [0, 0],
                    [0, 0]
                ])
    return None

