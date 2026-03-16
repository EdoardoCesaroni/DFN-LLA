import numpy as np

def HendersonQuandt1958(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function defines the HendersonQuandt1958 problem and its first and second order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 2, 1]

    Parameters:
        x (np.array): array of shape (1,)
        y (np.array): array of shape (1,)
        keyf (str): 'F', 'G', 'f', or 'g'
        keyxy (str or None): 'x', 'y', 'xx', 'xy', or 'yy'

    Returns:
        w: value or derivative
    """

    if keyf == 'dim':
        return 1, 1, 2, 1

    if keyxy is None:
        if keyf == 'F':
            return (0.5 * (x  + y) - 95) * x 
        elif keyf == 'G':
            return np.array([[0,200]])
        elif keyf == 'f':
            return (y + 0.5 * x  - 100) * y
        elif keyf == 'g':
            return np.array([
                [-y[0]]
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return x  + 0.5 * y - 95
            elif keyxy == 'y':
                return 0.5 * x 
            elif keyxy == 'xx':
                return 1
            elif keyxy == 'xy':
                return 0.5
            elif keyxy == 'yy':
                return 0

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[1], [-1]])
            elif keyxy == 'y':
                return np.array([[0], [0]])
            elif keyxy == 'xx':
                return np.array([[0], [0]])
            elif keyxy == 'xy':
                return np.array([[0], [0]])
            elif keyxy == 'yy':
                return np.array([[0], [0]])

        elif keyf == 'f':
            if keyxy == 'x':
                return 0.5 * y
            elif keyxy == 'y':
                return 2 * y + 0.5 * x  - 100
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0.5
            elif keyxy == 'yy':
                return 2

        elif keyf == 'g':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return -1
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0


