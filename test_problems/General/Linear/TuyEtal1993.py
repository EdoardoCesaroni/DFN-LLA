import numpy as np

def TuyEtal1993(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This file provides all functions defining TuyEtal93 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 3 4]
    """

    if keyxy is None:
        if keyf == 'dim':
            # Return the problem dimensions
            return 2, 2, 3, 4

        elif keyf == 'F':
            return -2 * x[0] + x[1] + 0.5 * y[0]

        elif keyf == 'G':
            if keyG == None:
                return np.array([x[0] + x[1] - 2, -x[0], -x[1]]).reshape(-1, 1)
            elif keyG == 'general':
                return np.array([x[0] + x[1] - 2]).reshape(-1, 1)
            elif keyG == 'box':
                return np.array([[0,np.inf], [0,np.inf]])


        elif keyf == 'f':
            return -4 * y[0] + y[1]

        elif keyf == 'g':
            g = np.array([-2 * x[0] + y[0] - y[1] + 2.5, 
                          x[0] - 3 * x[1] + y[1] - 2, -y[0], -y[1]])
            return g.reshape((4, 1))  # (dim_g, 1)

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
                return np.array([[1, 1], [-1, 0], [0, -1]])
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
                return np.array([-4, 1])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[-2, 0], [1, -3], [0, 0], [0, 0]])
            elif keyxy == 'y':
                return np.array([[1, -1], [0, 1], [-1, 0], [0, -1]])
            elif keyxy == 'xx':
                return np.zeros((8, 2))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))
