import numpy as np

def MitsosBarton2006Ex322(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining the MitsosBarton2006Ex322 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 2 3]
    """

    if keyf=='dim':
        return np.array([1, 1, 2, 3])
    
    if keyxy is None:
        if keyf == 'F':
            return (x + 0.6)**2 + y**2
        elif keyf == 'G':
            return np.array([[-1, 1]])
        elif keyf == 'f':
            return y**4 + (4/30)*(1 - x)*y**3 + (-0.02*x**2 + 0.16*x - 0.4)*y**2 + (0.004*x**3 - 0.036*x**2 + 0.08*x)*y
        elif keyf == 'g':
            return np.array([-y - 1, y - 1, 0.01*(1 + x**2) - y**2])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x + 0.6)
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
                return -(4/30)*y**3 + (-0.04*x + 0.16)*y**2 + (0.012*x**2 - 0.072*x + 0.08)*y
            elif keyxy == 'y':
                return 4*y**3 + (4/10)*(1 - x)*y**2 + 2*(-0.02*x**2 + 0.16*x - 0.4)*y + (0.004*x**3 - 0.036*x**2 + 0.08*x)
            elif keyxy == 'xx':
                return -0.04 * y**2 + (0.024*x - 0.072) * y
            elif keyxy == 'xy':
                return -(4/10)*y**2 + 2*(-0.04*x + 0.16)*y + (0.012*x**2 - 0.072*x + 0.08)
            elif keyxy == 'yy':
                return 12 * y**2 + (4/5)*(1 - x)*y + 2*(-0.02*x**2 + 0.16*x - 0.4)
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0, 0.02*x])
            elif keyxy == 'y':
                return np.array([-1, 1, -2*y])
            elif keyxy == 'xx':
                return np.array([0, 0, 0.02])
            elif keyxy == 'xy':
                return np.array([0, 0, 0])
            elif keyxy == 'yy':
                return np.array([0, 0, -2])
