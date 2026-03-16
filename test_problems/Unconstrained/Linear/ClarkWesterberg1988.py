import numpy as np

def ClarkWesterberg1988(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining ClarkWesterberg88 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 0 3]
    """

    if keyxy is None:
        if keyf == 'dim':
            # Return the problem dimensions
            return 1, 1, 0, 3

        elif keyf == 'F':
            return x - 4 * y

        elif keyf == 'G':
            # No equality constraint G(x) = 0
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))

        elif keyf == 'f':
            return y

        elif keyf == 'g':
            g = np.array([-2 * x + y, 2 * x + 5 * y - 108, 2 * x - 3 * y + 4])
            return g.reshape((3, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1  # (1, 1)
            elif keyxy == 'y':
                return -4  # (1, 1)
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([])  # (0, 1)
            elif keyxy == 'y':
                return np.array([])  # (0, 1)
            elif keyxy == 'xx':
                return np.array([])  # (0, 1)
            elif keyxy == 'xy':
                return np.array([])  # (0, 1)
            elif keyxy == 'yy':
                return np.array([])  # (0, 1)

        elif keyf == 'f':
            if keyxy == 'x':
                return 0  # (1, 1)
            elif keyxy == 'y':
                return 1  # (1, 1)
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([-2, 2, 2])  # (3, 1)
            elif keyxy == 'y':
                return np.array([1, 5, -3])  # (3, 1)
            elif keyxy == 'xx':
                return np.zeros((3, 1))
            elif keyxy == 'xy':
                return np.zeros((3, 1))
            elif keyxy == 'yy':
                return np.zeros((3, 1))
