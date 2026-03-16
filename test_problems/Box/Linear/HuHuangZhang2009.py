import numpy as np

def HuHuangZhang2009(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining HuHuangZhang2009 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 2 1 5]
    """

    if keyxy is None:
        if keyf == 'dim':
            # Return the problem dimensions
            return 1, 2, 1, 5

        elif keyf == 'F':
            return -4 * x[0] - y[0] - y[1]

        elif keyf == 'G':
            return np.array([[0, np.inf]]) 

        elif keyf == 'f':
            return -x[0] - 3 * y[0]

        elif keyf == 'g':
            g = np.array([x[0] + y[0] + y[1] - 25 / 9, 
                          x[0] + y[1] - 2, 
                          y[0] + y[1] - 8 / 9, 
                          -y[0], -y[1]])
            return g.reshape((5, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -4
            elif keyxy == 'y':
                return np.array([-1, -1])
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
                return np.zeros((1, 2))
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'f':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.array([-3, 0])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([1, 1, 0, 0, 0])
            elif keyxy == 'y':
                return np.array([[1, 1], [0, 1], [1, 1], [-1, 0], [0, -1]])
            elif keyxy == 'xx':
                return np.zeros((5, 1))
            elif keyxy == 'xy':
                return np.zeros((10, 1))
            elif keyxy == 'yy':
                return np.zeros((10, 2))
