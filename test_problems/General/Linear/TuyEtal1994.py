import numpy as np

def TuyEtal1994(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This file provides all functions defining TuyEtal94 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 3 3]
    """

    if keyxy is None:
        if keyf == 'dim':
            # Return the problem dimensions
            return 2, 2, 3, 3

        elif keyf == 'F':
            return 3 * x[0] + 2 * x[1] + y[0] + y[1]

        elif keyf == 'G':
            if keyG is None:
                return np.array([x[0] + x[1] + y[0] + y[1] - 4, -x[0], -x[1]]).reshape(-1,1)
            elif keyG == 'general':
                return np.array([x[0] + x[1] + y[0] + y[1] - 4]).reshape(-1, 1)
            if keyG == 'box':
                return np.array([[0, np.inf], [0, np.inf]])

        elif keyf == 'f':
            return 4 * y[0] + y[1]

        elif keyf == 'g':
            g = np.array([-3 * x[0] - 5 * x[1] - 6 * y[0] - 2 * y[1] + 15, -y[0], -y[1]])
            return g.reshape((3, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([3, 2])
            elif keyxy == 'y':
                return np.array([1, 1])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[1, 1], [-1, 0], [0, 0]])
            elif keyxy == 'y':
                return np.zeros((3, 2))
            elif keyxy == 'xx':
                return np.zeros((6, 2))
            elif keyxy == 'xy':
                return np.zeros((6, 2))
            elif keyxy == 'yy':
                return np.zeros((6, 2))

        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([4, 1])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[-3, -5], [0, 0], [0, 0]])
            elif keyxy == 'y':
                return np.array([[-6, -2], [-1, 0], [0, -1]])
            elif keyxy == 'xx':
                return np.zeros((6, 2))
            elif keyxy == 'xy':
                return np.zeros((6, 2))
            elif keyxy == 'yy':
                return np.zeros((6, 2))
