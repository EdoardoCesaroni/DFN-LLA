import numpy as np

def BialasKarwan1984a(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining BialasKarwan1984a problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 2 1 7]
    """

    if keyxy is None:
        if keyf == 'dim':
            return 1, 2, 1, 7

        elif keyf == 'F':
            return -x[0] - y[1]

        elif keyf == 'G':
            return np.array([[0, np.inf]])   # (dim_G, 1)

        elif keyf == 'f':
            return -y[1]

        elif keyf == 'g':
            # g(x,y) = A_x * x + A_y * y + b
            A_x = np.array([1, -1, -1, 1, 0, 0, 0])
            A_y = np.array([
                [ 1,  1],
                [-1,  1],
                [ 1,  1],
                [-1,  1],
                [ 0,  1],
                [-1,  0],
                [ 0, -1]
            ])
            b = np.array([-3, 1, -1, -1, -0.5, 0, 0])
            g = A_x * x[0] + A_y @ y + b
            return g.reshape((7, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.array([0, -1])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'G':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.array([[0, 0]])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return np.array([0, -1])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[1], [-1], [-1], [1], [0], [0], [0]])  # (dim_g, dim_x)
            elif keyxy == 'y':
                return np.array([
                    [ 1,  1],
                    [-1,  1],
                    [ 1,  1],
                    [-1,  1],
                    [ 0,  1],
                    [-1,  0],
                    [ 0, -1]
                ])  # (dim_g, dim_y)
            elif keyxy == 'xx':
                return np.zeros((7, 1))
            elif keyxy == 'xy':
                return np.zeros((14, 1))
            elif keyxy == 'yy':
                return np.zeros((14, 2))
