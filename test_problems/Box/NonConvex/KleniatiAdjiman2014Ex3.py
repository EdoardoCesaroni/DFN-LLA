import numpy as np

def KleniatiAdjiman2014Ex3(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function defines the KleniatiAdjiman2014Ex3 problem and its first and second order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 2, 2]
    """

    if keyf == 'dim':
        return 1, 1, 2, 2

    if keyxy is None:
        if keyf == 'F':
            return x[0] - y[0]
        elif keyf == 'G':
            # [dim_G, 1] = [2, 1]
            return np.array([[- 1, 1]])
        elif keyf == 'f':
            return 0.5 * x[0] * y[0]**2 - x[0] * y[0]**3
        elif keyf == 'g':
            # [dim_g, 1] = [2, 1]
            return np.array([-y[0] - 1, y[0] - 1])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1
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
                return np.array([-1, 1])
            elif keyxy == 'y':
                return np.array([0, 0])
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 1))

        elif keyf == 'f':
            if keyxy == 'x':
                return 0.5 * y[0]**2 - y[0]**3
            elif keyxy == 'y':
                return x[0] * y[0] - 3 * x[0] * y[0]**2
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return y[0] - 3 * y[0]**2
            elif keyxy == 'yy':
                return x[0] - 6 * x[0] * y[0]

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0]).reshape((2, 1))
            elif keyxy == 'y':
                return np.array([-1, 1]).reshape((2, 1))
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 1))
