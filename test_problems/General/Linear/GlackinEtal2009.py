import numpy as np

def GlackinEtal2009(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This file provides all functions defining GlackinEtal09 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 1 3 3]
    """

    if keyxy is None:
        if keyf == 'dim':
            # Return the problem dimensions
            return 2, 1, 3, 3

        elif keyf == 'F':
            return -2 * x[0] + 4 * x[1] + 3 * y

        elif keyf == 'G':
            if keyG == None:
                return np.vstack([x[0] - x[1] + 1, -x.reshape(-1,1)]).reshape(-1, 1)
            elif keyG == 'general':
                return np.array([x[0] - x[1] + 1]).reshape((-1, 1))
            elif keyG == 'box':
                return np.array([[0,np.inf], [0,np.inf]])
            
        elif keyf == 'f':
            return -y

        elif keyf == 'g':
            g = np.array([x[0] + x[1] + y - 4, 2 * x[0] + 2 * x[1] + y - 6, -y])
            return g.reshape((3, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([-2, 4])
            elif keyxy == 'y':
                return 3
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((1, 2))
            elif keyxy == 'yy':
                return 0

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[1, -1], [-1, 0], [0, -1]])
            elif keyxy == 'y':
                return np.zeros((3, 1))
            elif keyxy == 'xx':
                return np.zeros((6, 2))
            elif keyxy == 'xy':
                return np.zeros((3, 2))
            elif keyxy == 'yy':
                return np.zeros((3, 1))

        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return -1
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((1, 2))
            elif keyxy == 'yy':
                return 0

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[1, 1], [2, 2], [0, 0]])
            elif keyxy == 'y':
                return np.array([1, 1, -1])
            elif keyxy == 'xx':
                return np.zeros((6, 2))
            elif keyxy == 'xy':
                return np.zeros((3, 2))
            elif keyxy == 'yy':
                return np.zeros((3, 1))
