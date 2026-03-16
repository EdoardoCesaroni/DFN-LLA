import numpy as np

def Outrata1990Ex1e(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the Outrata1990Ex1e problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [2, 2, 0, 4]
    """
    if keyf == 'dim':
        return np.array([2, 2, 0, 4])
    
    if keyxy is None:
        if keyf == 'F':
            return 0.1 * np.dot(x, x) + 0.5 * np.sum((y - np.array([3, 4]))**2) - 12.5
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return 0.5 * np.dot(y, np.dot(np.array([[1, 3], [3, 10]]), y)) - np.dot(y, np.dot(np.array([[-1, 2], [3, -3]]), x))
        elif keyf == 'g':
            return np.vstack((
                np.dot(np.array([-0.333, 1]), y) - 2,
                np.dot(np.array([1, -0.333]), y) - 2,
                -y.reshape(-1, 1)
            ))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 0.2 * x
            elif keyxy == 'y':
                return y - np.array([3, 4])
            elif keyxy == 'xx':
                return 0.2 * np.eye(2)
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.eye(2)
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([])  # Empty array
            elif keyxy == 'y':
                return np.array([])  # Empty array
            elif keyxy == 'xx':
                return np.array([])  # Empty array
            elif keyxy == 'xy':
                return np.array([])  # Empty array
            elif keyxy == 'yy':
                return np.array([])  # Empty array
        elif keyf == 'f':
            if keyxy == 'x':
                return -np.dot(np.array([[-1, 3], [2, -3]]), y)
            elif keyxy == 'y':
                return np.dot(np.array([[1, 3], [3, 10]]), y) - np.dot(np.array([[-1, 2], [3, -3]]), x)
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return -np.array([[-1, 3], [2, -3]]).T
            elif keyxy == 'yy':
                return np.array([[1, 3], [3, 10]])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((4, 2))
            elif keyxy == 'y':
                return np.vstack((
                    np.array([[-0.333, 1], [1, -0.333]]),
                    -np.eye(2)
                ))
            elif keyxy == 'xx':
                return np.zeros((8, 2))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))


