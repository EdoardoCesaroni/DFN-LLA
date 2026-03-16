import numpy as np

def Yezza1996Ex31(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the Yezza1996Ex31 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 2, 2]
    """
    if keyf == 'dim':
        return np.array([1, 1, 2, 2])
    
    if keyxy is None:
        if keyf == 'F':
            return -(4 * x[0] - 3) * y[0] + 2 * x[0] + 1
        elif keyf == 'G':
            return np.array([[0,1]])
        elif keyf == 'f':
            return -(1 - 4 * x[0]) * y[0] - 2 * x[0] - 2
        elif keyf == 'g':
            return np.array([-y[0], y[0] - 1]).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -4 * y + 2
            elif keyxy == 'y':
                return -4 * x + 3
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return -4
            elif keyxy == 'yy':
                return 0
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([0, 0]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 1))
        elif keyf == 'f':
            if keyxy == 'x':
                return 4 * y - 2
            elif keyxy == 'y':
                return 4 * x - 1
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 4
            elif keyxy == 'yy':
                return 0
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([-1, 1]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 1))


