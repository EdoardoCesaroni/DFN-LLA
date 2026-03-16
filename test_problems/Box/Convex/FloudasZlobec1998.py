import numpy as np

def FloudasZlobec1998(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the FloudasZlobec1998 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 2 2 6]
    """
    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [1, 2, 2, 6]
        return dim_x, dim_y, dim_G, dim_g

    if keyxy is None:
        if keyf == 'F':
            return x**3 * y[0] + y[1]
        elif keyf == 'G':
            return np.array([[0,1]])  
        elif keyf == 'f':
            return -y[1]
        elif keyf == 'g':
            return np.vstack([(-y - np.array([1, 0])).reshape(-1,1),
                               (y - np.array([1, 100])).reshape(-1,1), 
                               x * y[0] - 10, y[0]**2 + x * y[1] - 1])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 3 * x**2 * y[0]
            elif keyxy == 'y':
                return np.array([x**3, 1])
            elif keyxy == 'xx':
                return 6 * x * y[0]
            elif keyxy == 'xy':
                return np.array([3 * x**2, 0])
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1])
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
                return 0
            elif keyxy == 'y':
                return np.array([0, -1])
            elif keyxy == 'xx':
                return np.zeros((1, 1))
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0, 0, 0, y[0], y[1]])
            elif keyxy == 'y':
                return np.array([-np.eye(2), np.eye(2), x, 0, 2 * y[0], x])
            elif keyxy == 'xx':
                return np.zeros((6, 1))
            elif keyxy == 'xy':
                return np.concatenate([np.zeros((8, 1)), np.array([1, 0, 0, 1])])
            elif keyxy == 'yy':
                return np.concatenate([np.zeros((10, 2)), np.array([[2, 0], [0, 0]])])
