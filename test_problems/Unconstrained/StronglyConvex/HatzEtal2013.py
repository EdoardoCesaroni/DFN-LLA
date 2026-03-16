import numpy as np

def HatzEtal2013(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function defines the HatzEtal2013 problem and its first and second order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 2, 0, 2]

    Parameters:
        x (np.array): array of shape (1,)
        y (np.array): array of shape (2,)
        keyf (str): 'F', 'G', 'f', or 'g'
        keyxy (str or None): 'x', 'y', 'xx', 'xy', or 'yy'

    Returns:
        w: value or derivative
    """

    if keyf == 'dim':
        return 1, 2, 0, 2

    if keyxy is None:
        if keyf == 'F':
            return -x[0] + 2 * y[0] + y[1]
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # No upper-level constraints
        elif keyf == 'f':
            return (x[0] - y[0]) ** 2 + y[1] ** 2
        elif keyf == 'g':
            return np.array([
                [-y[0]],
                [-y[1]]
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.array([2, 1])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([[0], [0]])
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'G':
            if keyxy in ['x', 'y', 'xx', 'xy', 'yy']:
                return np.empty((0, 1))

        elif keyf == 'f':
            if keyxy == 'x':
                return 2 * (x[0] - y[0])
            elif keyxy == 'y':
                return np.array([2 * (y[0] - x[0]), 2 * y[1]])
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return np.array([[-2], [0]])
            elif keyxy == 'yy':
                return np.array([
                    [2, 0],
                    [0, 2]
                ])

        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((2, 1))
            elif keyxy == 'y':
                return np.array([
                    [-1, 0],
                    [0, -1]
                ])
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((4, 1))
            elif keyxy == 'yy':
                return np.zeros((4, 2))
