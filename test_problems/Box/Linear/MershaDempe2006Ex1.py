import numpy as np

def MershaDempe2006Ex1(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining MershaDempe2006Ex1 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 1 5]
    """

    if keyxy is None:
        if keyf == 'dim':
            # Return the problem dimensions
            return 1, 1, 1, 5

        elif keyf == 'F':
            return x[0] - 8 * y[0]

        elif keyf == 'G':
            return np.array([[0,np.inf]]) 

        elif keyf == 'f':
            return y[0]

        elif keyf == 'g':
            g = np.array([5 * x[0] - 2 * y[0] - 33, -x[0] - 2 * y[0] + 9, -7 * x[0] + 3 * y[0] - 5, x[0] + y[0] - 15, -y[0]])
            return g.reshape((5, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return -8
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'G':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return 0
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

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
                return np.array([5, -1, -7, 1, 0])
            elif keyxy == 'y':
                return np.array([-2, -2, 3, 1, -1])
            elif keyxy == 'xx':
                return np.zeros((5, 1))
            elif keyxy == 'xy':
                return np.zeros((5, 1))
            elif keyxy == 'yy':
                return np.zeros((5, 1))
