import numpy as np

def LucchettiEtal1987(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function defines the LucchettiEtal1987 bilevel problem.
    Problem dimensions: [dim_x dim_y dim_G dim_g] = [1 1 2 2]
    """
    
    if keyf == 'dim':
        return 1, 1, 2, 2

    if keyxy is None:
        if keyf == 'F':
            return (1 - x) / 2 + x * y
        elif keyf == 'G':
            return np.array([[0,1]])
        elif keyf == 'f':
            return (x - 1) * y
        elif keyf == 'g':
            return np.array([-y, y - 1])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1 / 2 + y
            elif keyxy == 'y':
                return x
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 1
            elif keyxy == 'yy':
                return 0

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1])
            elif keyxy == 'y':
                return np.array([0, 0])
            elif keyxy == 'xx':
                return np.array([0, 0])
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return np.array([0, 0])

        elif keyf == 'f':
            if keyxy == 'x':
                return y
            elif keyxy == 'y':
                return x - 1
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 1
            elif keyxy == 'yy':
                return 0

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([-1, 1])
            elif keyxy == 'xx':
                return np.array([0, 0])
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return np.array([0, 0])


