import numpy as np

def LanWenShihLee2007(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining LanWenShihLee2007 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 1 7]
    """

    if keyxy is None:
        if keyf == 'dim':
            # Return the problem dimensions
            return 1, 1, 1, 7

        elif keyf == 'F':
            return 2 * x[0] - 11 * y[0]

        elif keyf == 'G':
            return np.array([[0, np.inf]]) 

        elif keyf == 'f':
            return x[0] + 3 * y[0]

        elif keyf == 'g':
            g = np.array([1, 2, 3, 1, -4, -1, 0]) * x[0] + \
                np.array([-2, -1, 4, 7, 5, -4, -1]) * y[0] + \
                np.array([-4, -24, -96, -126, -65, 8, 0])
            return g.reshape((7, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2
            elif keyxy == 'y':
                return -11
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
                return 1
            elif keyxy == 'y':
                return 3
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([1, 2, 3, 1, -4, -1, 0])
            elif keyxy == 'y':
                return np.array([-2, -1, 4, 7, 5, -4, -1])
            elif keyxy == 'xx':
                return np.zeros((7, 1))
            elif keyxy == 'xy':
                return np.zeros((7, 1))
            elif keyxy == 'yy':
                return np.zeros((7, 1))
