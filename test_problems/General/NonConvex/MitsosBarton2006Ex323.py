import numpy as np

def MitsosBarton2006Ex323(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This file provides all functions defining the MitsosBarton2006Ex323 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 3 3]
    """
    if keyf=='dim':
        return np.array([1, 1, 3, 3])
    
    if keyxy is None:
        if keyf == 'F':
            return x**2
        elif keyf == 'G':
            if keyG is None:
                return np.array([-x - 1, x - 1, 1 + x - 9*x**2 - y]).reshape(-1, 1)
            elif keyG == 'general':
                return np.array([1 + x - 9*x**2 - y]).reshape(-1, 1)
            elif keyG == 'box':
                return np.array([[-1,1]])
        elif keyf == 'f':
            return y
        elif keyf == 'g':
            return np.array([-y - 1, y - 1, y**2 * (x - 0.5)])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x
            elif keyxy == 'y':
                return 0
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1, 1 - 18 * x])
            elif keyxy == 'y':
                return np.array([0, 0, -1])
            elif keyxy == 'xx':
                return np.array([0, 0, -18])
            elif keyxy == 'xy':
                return np.array([0, 0, 0])
            elif keyxy == 'yy':
                return np.array([0, 0, 0])
        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return 1
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0, y**2])
            elif keyxy == 'y':
                return np.array([-1, 1, 2 * y * (x - 0.5)])
            elif keyxy == 'xx':
                return np.array([0, 0, 0])
            elif keyxy == 'xy':
                return np.array([0, 0, 2 * y])
            elif keyxy == 'yy':
                return np.array([0, 0, 2 * (x - 0.5)])

