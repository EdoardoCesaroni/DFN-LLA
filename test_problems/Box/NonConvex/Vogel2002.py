import numpy as np

def Vogel2002(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the Vogel2002 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 2, 1]
    """
    if keyf == 'dim':
        return [1, 1, 2, 1]
    
    if keyxy is None:
        if keyf == 'F':
            return (y + 1)**2
        elif keyf == 'G':
            return np.array([[-3, 2]])
        elif keyf == 'f':
            return y**3 - 3 * y
        elif keyf == 'g':
            return x - y
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return 2 * y + 2
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([0, 0]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 1))
        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return 3 * y**2 - 3
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 6 * y
        elif keyf == 'g':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return -1
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0


