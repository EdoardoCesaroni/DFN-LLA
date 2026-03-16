import numpy as np

def MorganPatrone2006a(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the MorganPatrone2006a problem
    and their first and second order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 2, 2]
    """
    
    if keyf == 'dim':
        return np.array([1, 1, 2, 2])

    if keyxy is None:
        if keyf == 'F':
            return -(x + y)
        elif keyf == 'G':
            return np.array([[-0.5, 0.5]])
        elif keyf == 'f':
            return x * y
        elif keyf == 'g':
            return np.array([-y - 1, y - 1])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return -1
            elif keyxy in ['xx', 'xy', 'yy']:
                return 0
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1])
            elif keyxy == 'y':
                return np.array([0, 0])
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.array([0, 0])
        elif keyf == 'f':
            if keyxy == 'x':
                return y
            elif keyxy == 'y':
                return x
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 1
            elif keyxy == 'yy':
                return 0
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([-1, 1])
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.array([0, 0])

