import numpy as np

def HaurieSavardWhite1990(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining HaurieSavardWhite1990 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 0 4]
    """

    if keyxy is None:
        if keyf == 'dim':
            # Return the problem dimensions
            return 1, 1, 0, 4

        elif keyf == 'F':
            return x + 5 * y

        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # No constraints

        elif keyf == 'f':
            return -y

        elif keyf == 'g':
            g = np.array([-3 * x + 2 * y - 6, 3 * x + 4 * y - 48, 2 * x - 5 * y - 9, -x - y + 8])
            return g.reshape((4, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return 5
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([])  # No partials
            elif keyxy == 'y':
                return np.array([])  # No partials
            elif keyxy == 'xx':
                return np.zeros((0, 1))
            elif keyxy == 'xy':
                return np.zeros((0, 1))
            elif keyxy == 'yy':
                return np.zeros((0, 1))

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
                return np.array([-3, 3, 2, -1])
            elif keyxy == 'y':
                return np.array([2, 4, -5, -1])
            elif keyxy == 'xx':
                return np.zeros((4, 1))
            elif keyxy == 'xy':
                return np.zeros((4, 1))
            elif keyxy == 'yy':
                return np.zeros((4, 1))
