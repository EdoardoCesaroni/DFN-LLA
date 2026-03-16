import numpy as np

def BenAyedBlair1990a(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining BenAyedBlair1990a problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 2 2 4]
    """

    if keyxy is None:
        if keyf == 'dim':
            return 1, 2, 2, 4

        elif keyf == 'F':
            return -1.5 * x[0] - 6 * y[0] - y[1]

        elif keyf == 'G':
            return np.array([[0,1]])   # (dim_G, 1)

        elif keyf == 'f':
            return -y[0] - 5 * y[1]

        elif keyf == 'g':
            g1 = x[0] + 3 * y[0] + y[1] - 5
            g2 = 2 * x[0] + y[0] + 3 * y[1] - 5
            g3 = -y[0]
            g4 = -y[1]
            return np.array([[g1], [g2], [g3], [g4]])  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1.5
            elif keyxy == 'y':
                return np.array([-6, -1])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[-1], [1]])  # (dim_G, dim_x)
            elif keyxy == 'y':
                return np.zeros((2, 2))
            elif keyxy == 'xx':
                return np.zeros((2, 1))  # (dim_G, dim_x)
            elif keyxy == 'xy':
                return np.zeros((4, 1))  # (dim_G * dim_y, dim_x)
            elif keyxy == 'yy':
                return np.zeros((4, 2))  # (dim_G * dim_y, dim_y)

        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return np.array([-1, -5])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[1], [2], [0], [0]])  # (dim_g, dim_x)
            elif keyxy == 'y':
                return np.array([
                    [ 3,  1],
                    [ 1,  3],
                    [-1,  0],
                    [ 0, -1]
                ])  # (dim_g, dim_y)
            elif keyxy == 'xx':
                return np.zeros((4, 1))  # (dim_g, dim_x)
            elif keyxy == 'xy':
                return np.zeros((8, 1))  # (dim_g * dim_y, dim_x)
            elif keyxy == 'yy':
                return np.zeros((8, 2))  # (dim_g * dim_y, dim_y)
