import numpy as np

def MitsosBarton2006Ex324(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining the MitsosBarton2006Ex324 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 2 2]
    """
    if keyf=='dim':
        return np.array([1, 1, 2, 2])
    
    if keyxy is None:
        if keyf == 'F':
            return  x**2 - y
        elif keyf == 'G':
            return  np.array([[0, 1]])
        elif keyf == 'f':
            return  ((y - 1 - 0.1 * x) ** 2 - 0.5 - 0.5 * x) ** 2
        elif keyf == 'g':
            return  np.array([-y, y - 3])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return  2 * x
            elif keyxy == 'y':
                return  -1
            elif keyxy == 'xx':
                return  2
            elif keyxy == 'xy':
                return  0
            elif keyxy == 'yy':
                return  0
        elif keyf == 'G':
            if keyxy == 'x':
                return  np.array([-1, 1])
            elif keyxy == 'y':
                return  np.array([0, 0])
            elif keyxy == 'xx':
                return  np.array([0, 0])
            elif keyxy == 'xy':
                return  np.array([0, 0])
            elif keyxy == 'yy':
                return  np.array([0, 0])
        elif keyf == 'f':
            xy = y - 1 - 0.1 * x
            if keyxy == 'x':
                return  2 * (xy**2 - 0.5 - 0.5 * x) * (-0.2 * xy - 0.5)
            elif keyxy == 'y':
                return  4 * (xy**2 - 0.5 - 0.5 * x) * xy
            elif keyxy == 'xx':
                return  2 * (-0.2 * xy - 0.5)**2 + 0.04 * (xy**2 - 0.5 - 0.5 * x)
            elif keyxy == 'xy':
                return  4 * xy * (-0.2 * xy - 0.5) - 0.4 * (xy**2 - 0.5 - 0.5 * x)
            elif keyxy == 'yy':
                return  8 * xy**2 + 4 * (xy**2 - 0.5 - 0.5 * x)
        elif keyf == 'g':
            if keyxy == 'x':
                return  np.array([0, 0])
            elif keyxy == 'y':
                return  np.array([-1, 1])
            elif keyxy == 'xx':
                return  np.array([0, 0])
            elif keyxy == 'xy':
                return  np.array([0, 0])
            elif keyxy == 'yy':
                return  np.array([0, 0])
