import numpy as np

def ClarkWesterberg1990b(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining ClarkWesterberg90b problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 2 2 5]
    """

    if keyxy is None:
        if keyf == 'dim':
            return 1, 2, 2, 5

        elif keyf == 'F':
            return -x - 3 * y[0] + 2 * y[1]

        elif keyf == 'G':
            return np.array([[0,8]]) 

        elif keyf == 'f':
            return -y[0]

        elif keyf == 'g':
            g = np.array([0, 0, -2, 8, -2]) * x + \
                np.array([[-1, 0], [1, 0], [1, 4], [3, -2], [1, -3]]) @ y + \
                np.array([0, -4, -16, -48, 12])
            return g.reshape((5, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.array([-3, 2])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1])
            elif keyxy == 'y':
                return np.zeros((2, 2))
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((4, 1))
            elif keyxy == 'yy':
                return np.zeros((4, 2))

        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return np.array([-1, 0])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0, -2, 8, -2])
            elif keyxy == 'y':
                return np.array([[-1, 0], [1, 0], [1, 4], [3, -2], [1, -3]])
            elif keyxy == 'xx':
                return np.zeros((5, 1))
            elif keyxy == 'xy':
                return np.zeros((10, 1))
            elif keyxy == 'yy':
                return np.zeros((10, 2))
