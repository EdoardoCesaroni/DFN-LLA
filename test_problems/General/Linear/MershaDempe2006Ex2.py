import numpy as np

def MershaDempe2006Ex2(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This file provides all functions defining MershaDempe2006Ex2 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 2 2]
    """

    if keyxy is None:
        if keyf == 'dim':
            # Return the problem dimensions
            return 1, 1, 2, 2

        elif keyf == 'F':
            return -x - 2 * y

        elif keyf == 'G':
            if keyG == None:
                return np.array([-2 * x + 3 * y - 12, x + y - 14]).reshape(-1, 1)
            elif keyG == 'general':
                return np.array([-2 * x + 3 * y - 12, x + y - 14]).reshape(-1, 1)
            elif keyG == 'box':
                return np.array([[-np.inf,np.inf]])
            
        elif keyf == 'f':
            return -y

        elif keyf == 'g':
            g = np.array([-3 * x + y + 3, 3 * x + y - 30])
            return g.reshape((2, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return -2
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-2, 1])
            elif keyxy == 'y':
                return np.array([3, 1])
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 1))

        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return -1
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([-3, 3])
            elif keyxy == 'y':
                return np.array([1, 1])
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 1))
