import numpy as np

def GumusFloudas2001Ex5(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function defines the GumusFloudas2001Ex5 problem and its first and second order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 2, 2, 6]
    """
    a = 0.0332333

    if keyf == 'dim':
        return 1, 2, 2, 6

    if keyxy is None:
        if keyf == 'F':
            return x[0]
        elif keyf == 'G':
            return np.array([[0.1,10.]])
        elif keyf == 'f':
            return -y[0] + 0.5864 * (y[0] ** 0.67)
        elif keyf == 'g':
            return np.array([
                [-y[0]+0.1],
                [-y[1]+0.1],
                [y[0] - 10],
                [y[1] - 10],
                [a / y[1] + 0.1 * y[0] - 1],
                [(4 * x[0] + 2 * x[0] ** (-0.71)) / y[1] + a * x[0] ** (-1.3) - 1]
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return np.array([0, 0])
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
                return np.array([
                    -1 + 0.392888 * y[0] ** (-0.33),
                    0
                ])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.array([
                    [-0.12965304 * y[0] ** (-1.33), 0],
                    [0, 0]
                ])

        elif keyf == 'g':
            if keyxy == 'x':
                w = np.zeros((6, 1))
                w[5, 0] = (4 - 1.42 * x[0] ** (-1.71)) / y[1] - a * 1.3 * x[0] ** (-2.3)
            elif keyxy == 'y':
                w = np.array([
                    [-1, 0],
                    [0, -1],
                    [1, 0],
                    [0, 1],
                    [0.1, -a / y[1] ** 2],
                    [0, -(4 * x[0] + 2 * x[0] ** (-0.71)) / y[1] ** 2]
                ])
            elif keyxy == 'xx':
                w = np.zeros((6, 1))
                w[5, 0] = 2.4282 * x[0] ** (-2.71) / y[1] + a * 2.99 * x[0] ** (-3.3)
            elif keyxy == 'xy':
                w = np.zeros((12, 1))
                w[11, 0] = -(4 - 1.42 * x[0] ** (-1.71)) / y[1] ** 2
            elif keyxy == 'yy':
                w = np.zeros((12, 2))
                w[9, 1] = 2 * a / y[1] ** 3
                w[11, 1] = 2 * (4 * x[0] + 2 * x[0] ** (-0.71)) / y[1] ** 3

    return w
