import numpy as np

def BardFalk1982Ex2(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining BardFalk1982Ex2 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 2 5]
    """

    if keyxy is None:
        if keyf == 'dim':
            return 2, 2, 2, 5

        elif keyf == 'F':
            return -2 * x[0] + x[1] + 0.5 * y[0]

        elif keyf == 'G':
            # Inequality constraint G(x) <= 0, size (2, 1)
            return np.array([[0,np.inf], [0,np.inf]]) 


        elif keyf == 'f':
            return x[0] + x[1] - 4 * y[0] + y[1]

        elif keyf == 'g':
            # Inequality constraints g(x, y) <= 0, size (5, 1)
            g1 = -2 * x[0] + y[0] - y[1] + 2.5
            g2 = x[0] - 3 * x[1] + y[1] - 2
            g3 = x[0] + x[1] - 2
            g4 = -y[0]
            g5 = -y[1]
            return np.array([[g1], [g2], [g3], [g4], [g5]])  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([-2, 1])
            elif keyxy == 'y':
                return np.array([0.5, 0])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[-1, 0], [0, -1]])  # (dim_G, dim_x)
            elif keyxy == 'y':
                return np.zeros((2, 2))
            elif keyxy == 'xx':
                return np.zeros((4, 2))  # (dim_G * dim_x, dim_x)
            elif keyxy == 'xy':
                return np.zeros((4, 2))  # (dim_G * dim_y, dim_x)
            elif keyxy == 'yy':
                return np.zeros((4, 2))  # (dim_G * dim_y, dim_y)

        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([1, 1])
            elif keyxy == 'y':
                return np.array([-4, 1])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([
                    [-2,  0],
                    [ 1, -3],
                    [ 1,  1],
                    [ 0,  0],
                    [ 0,  0]
                ])  # (dim_g, dim_x)

            elif keyxy == 'y':
                return np.array([
                    [ 1, -1],
                    [ 0,  1],
                    [ 0,  0],
                    [-1,  0],
                    [ 0, -1]
                ])  # (dim_g, dim_y)

            elif keyxy == 'xx':
                return np.zeros((10, 2))  # (dim_g * dim_x, dim_x)

            elif keyxy == 'xy':
                return np.zeros((10, 2))  # (dim_g * dim_y, dim_x)

            elif keyxy == 'yy':
                return np.zeros((10, 2))  # (dim_g * dim_y, dim_y)
