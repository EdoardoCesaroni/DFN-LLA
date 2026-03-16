import numpy as np

def MitsosBarton2006Ex320(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining the MitsosBarton2006Ex320 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 2 2]
    """
    if keyf=='dim':
        return np.array([1, 1, 2, 2])
    
    if keyxy is None:
        if keyf == 'F':
            return (x - 0.25)**2 + y**2
        elif keyf == 'G':
            return np.array([[-1, 1]])
        elif keyf == 'f':
            return y**3 / 3 - x**2 * y
        elif keyf == 'g':
            return np.array([-y - 1, y - 1])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x - 0.25)
            elif keyxy == 'y':
                return 2 * y
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1])
            elif keyxy == 'y':
                return np.array([0, 0])
            elif keyxy == 'xx':
                return np.array([0, 0])
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return np.array([0, 0])
        elif keyf == 'f':
            if keyxy == 'x':
                return -2 * x * y
            elif keyxy == 'y':
                return y**2 - x**2
            elif keyxy == 'xx':
                return -2 * y
            elif keyxy == 'xy':
                return -2 * x
            elif keyxy == 'yy':
                return 2 * y
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([-1, 1])
            elif keyxy == 'xx':
                return np.array([0, 0])
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return np.array([0, 0])
