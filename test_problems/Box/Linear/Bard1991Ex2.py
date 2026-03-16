import numpy as np

def Bard1991Ex2(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining Bard1991Ex2 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 2 1 5]  
    """

    if keyxy is None:
        if keyf == 'dim':
            return 1, 2, 1, 5

        elif keyf == 'F':
            return -x[0] + 10 * y[0] - y[1]

        elif keyf == 'G':
            return np.array([[0,np.inf]])   # (dim_G, 1)

        elif keyf == 'f':
            return -y[0] - y[1]

        elif keyf == 'g':
            # Inequality constraints g(x, y) <= 0, size (5, 1)
            g1 = x[0] + y[0] - 1
            g2 = x[0] + y[1] - 1
            g3 = y[0] + y[1] - 1
            g4 = -y[0]
            g5 = -y[1]
            return np.array([[g1], [g2], [g3], [g4], [g5]])  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.array([10, -1])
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
                return np.array([0, 0])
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
                return np.array([-1, -1])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[1], [1], [0], [0], [0]])  # (dim_g, 1)
            elif keyxy == 'y':
                return np.array([
                    [1, 0],
                    [0, 1],
                    [1, 1],
                    [-1, 0],
                    [0, -1]
                ])  # (dim_g, dim_y)
            elif keyxy == 'xx':
                return np.zeros((5, 1))  # (dim_g, 1)
            elif keyxy == 'xy':
                return np.zeros((10, 1))  # (dim_g * dim_y, 1)
            elif keyxy == 'yy':
                return np.zeros((10, 2))  # (dim_g * dim_y, dim_y)
