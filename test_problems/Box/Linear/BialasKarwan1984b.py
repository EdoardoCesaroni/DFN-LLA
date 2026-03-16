import numpy as np

def BialasKarwan1984b(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining BialasKarwan1984b problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 1 6]
    """

    if keyxy is None:
        if keyf == 'dim':
            return 1, 1, 1, 6

        elif keyf == 'F':
            return -y[0]

        elif keyf == 'G':
            return np.array([[0, np.inf]])   # (dim_G, 1)

        elif keyf == 'f':
            return y[0]

        elif keyf == 'g':
            # g(x,y) = A_x * x + A_y * y + b
            A_x = np.array([-1, 1, -1, 1, 2, 0])
            A_y = np.array([-2, 2, 2, -2, -1, -1])
            b = np.array([10, -38, -18, -6, -21, 0])
            g = A_x * x[0] + A_y * y[0] + b
            return g.reshape((6, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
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
                return np.array([[-1], [1], [-1], [1], [2], [0]])  # (dim_g, dim_x)
            elif keyxy == 'y':
                return np.array([[-2], [2], [2], [-2], [-1], [-1]])  # (dim_g, dim_y)
            elif keyxy == 'xx':
                return np.zeros((6, 1))
            elif keyxy == 'xy':
                return np.zeros((6, 1))
            elif keyxy == 'yy':
                return np.zeros((6, 1))
