import numpy as np

def BenAyedBlair1990b(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining BenAyedBlair1990b problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 1 4]
    """

    if keyxy is None:
        if keyf == 'dim':
            return 1, 1, 1, 4

        elif keyf == 'F':
            return -x[0] - y[0]

        elif keyf == 'G':
            return np.array([[0,np.inf]])   # (dim_G, 1)

        elif keyf == 'f':
            return y[0]

        elif keyf == 'g':
            # Inequality constraints g(x, y) <= 0, size (4, 1)
            A_x = np.array([-4, 1, 3, 0])
            A_y = np.array([-3, 2, 1, -1])
            b = np.array([19, -11, -13, 0])
            g = A_x * x[0] + A_y * y[0] + b
            return g.reshape((4, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return -1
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
                return np.array([[-4], [1], [3], [0]])  # (dim_g, dim_x)
            elif keyxy == 'y':
                return np.array([[-3], [2], [1], [-1]])  # (dim_g, dim_y)
            elif keyxy == 'xx':
                return np.zeros((4, 1))  # (dim_g, dim_x)
            elif keyxy == 'xy':
                return np.zeros((4, 1))  # (dim_g, dim_y)
            elif keyxy == 'yy':
                return np.zeros((4, 1))  # (dim_g, dim_y)
