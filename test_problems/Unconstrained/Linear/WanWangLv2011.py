import numpy as np

def WanWangLv2011(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the WanWangLv2011 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [2, 3, 0, 8]
    """
    if keyf == 'dim':
        return np.array([2, 3, 0, 8])
    
    if keyxy is None:
        if keyf == 'F':
            return (1 + np.array([1, -1]) @ x + 2 * y[1]) * (8 - x[0] + np.array([-2, 1, 5]) @ y)
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # Empty array
        elif keyf == 'f':
            return np.array([2, -1, 1]) @ y
        elif keyf == 'g':
            return np.vstack((
                np.array([-1, 1, 1]) @ y - 1,
                2 * x[0] + np.array([-1, 2, -0.5]) @ y - 1,
                2 * x[1] + np.array([2, -1, -0.5]) @ y - 1,
                -x.reshape(-1, 1),
                -y.reshape(-1, 1)
            ))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([
                    8 - x[0] + np.array([-2, 1, 5]) @ y - (1 + x[0] - x[1] + 2 * y[1]),
                    -(8 - x[0] + np.array([-2, 1, 5]) @ y)
                ])
            elif keyxy == 'y':
                return np.array([-2, 1, 5]).reshape(-1, 1) * (1 + x[0] - x[1] + 2 * y[1]) + \
                       np.array([0, 2 * (8 - x[0] + np.array([-2, 1, 5]) @ y), 0]).reshape(-1, 1)
            elif keyxy == 'xx':
                return np.array([[-2, 1], [1, 0]])
            elif keyxy == 'xy':
                return np.array([[-2, 2], [-1, -1], [5, -5]])
            elif keyxy == 'yy':
                return np.array([[0, -4, 0], [-4, 4, 10], [0, 10, 0]])
        elif keyf == 'G':
            return np.array([])  # Empty array for all cases
        elif keyf == 'f':
            if keyxy == 'x':
                return np.zeros((2,))
            elif keyxy == 'y':
                return np.array([2, -1, 1])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((3, 2))
            elif keyxy == 'yy':
                return np.zeros((3, 3))
        elif keyf == 'g':
            if keyxy == 'x':
                return np.vstack((
                    np.array([[0, 0], [2, 0], [0, 2]]),
                    -np.eye(2),
                    np.zeros((3, 2))
                ))
            elif keyxy == 'y':
                return np.vstack((
                    np.array([[-1, 1, 1], [-1, 2, -0.5], [2, -1, -0.5]]),
                    np.zeros((2, 3)),
                    -np.eye(3)
                ))
            elif keyxy == 'xx':
                return np.zeros((16, 2))
            elif keyxy == 'xy':
                return np.zeros((24, 2))
            elif keyxy == 'yy':
                return np.zeros((24, 3))
