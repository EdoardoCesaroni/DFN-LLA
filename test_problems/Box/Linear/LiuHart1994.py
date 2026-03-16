import numpy as np

def LiuHart1994(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining LiuHart1994 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 1 4]
    """

    if keyxy is None:
        if keyf == 'dim':
            return 1, 1, 1, 4

        elif keyf == 'F':
            return -x[0] - 3 * y[0]

        elif keyf == 'G':
            return np.array([[0,np.inf]]) 

        elif keyf == 'f':
            return y[0]

        elif keyf == 'g':
            g = np.array([-x[0] + y[0] - 3, x[0] + 2 * y[0] - 12, 4 * x[0] - y[0] - 12, -y[0]])
            return g.reshape((4, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return -3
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
                return np.array([-1, 1, 4, 0])
            elif keyxy == 'y':
                return np.array([1, 2, -1, -1])
            elif keyxy == 'xx':
                return np.zeros((4, 1))
            elif keyxy == 'xy':
                return np.zeros((4, 1))
            elif keyxy == 'yy':
                return np.zeros((4, 1))
