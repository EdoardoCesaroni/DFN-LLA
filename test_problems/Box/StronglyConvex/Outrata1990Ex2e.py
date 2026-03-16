import numpy as np

def Outrata1990Ex2e(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the Outrata1990Ex2e problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 2, 1, 4]
    """
    if keyf == 'dim':
        return [1, 2, 1, 4]
    
    if keyxy is None:
        if keyf == 'F':
            return 0.5 * np.sum((y - np.array([3, 4]))**2)
        elif keyf == 'G':
            return np.array([[0,np.inf]])
        elif keyf == 'f':
            return 0.5 * np.dot(y, np.dot(np.array([[1 + x[0], 0], [0, 1]]), y)) - np.dot(np.array([3 + 1.333 * x[0], x[0]]), y)
        elif keyf == 'g':
            return np.vstack((
                np.dot(np.array([-0.333 + 0.1 * x[0], 1]), y) - x[0],
                np.dot(np.array([1, -0.333 - 0.1 * x[0]]), y) - 2,
                -y.reshape(-1, 1)
            ))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return y - np.array([3, 4])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.eye(2)
        elif keyf == 'G':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.zeros((1, 2))
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return 0.5 * y[0]**2 - np.dot(np.array([1.333, 1]), y)
            elif keyxy == 'y':
                return np.dot(np.array([[1 + x[0], 0], [0, 1]]), y) - np.array([3 + 1.333 * x[0], x[0]])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([[y[0] - 1.333], [-1]])
            elif keyxy == 'yy':
                return np.array([[1 + x[0], 0], [0, 1]])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([
                    [0.1 * y[0] - 1],
                    [-0.1 * y[1]],
                    [0],
                    [0]
                ])
            elif keyxy == 'y':
                return np.vstack((
                    np.array([[-0.333 + 0.1 * x[0], 1]]),
                    np.array([[1, -0.333 - 0.1 * x[0]]]),
                    -np.eye(2)
                ))
            elif keyxy == 'xx':
                return np.zeros((4, 1))
            elif keyxy == 'xy':
                return np.array([0.1, 0, 0, -0.1, 0, 0, 0, 0]).reshape(-1, 1)
            elif keyxy == 'yy':
                return np.zeros((8, 2))


