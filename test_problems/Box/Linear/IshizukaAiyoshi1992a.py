import numpy as np

def IshizukaAiyoshi1992a(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function defines the IshizukaAiyoshi1992a problem and its first and second order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 2, 1, 5]

    Parameters:
        x (np.array): array of shape (1,)
        y (np.array): array of shape (2,)
        keyf (str): 'F', 'G', 'f', or 'g'
        keyxy (str or None): 'x', 'y', 'xx', 'xy', or 'yy'

    Returns:
        w: value or derivative
    """

    M = 1.5

    if keyf == 'dim':
        return 1, 2, 1, 5

    if keyxy is None:
        if keyf == 'F':
            return x[0] * y[1]**2
        elif keyf == 'G':
            return np.array([[-M,np.inf]])  
        elif keyf == 'f':
            return y[0]
        elif keyf == 'g':
            # [dim_g, 1] = [5, 1]
            A = np.array([
                [0., 0.],
                [-1., 0.],
                [1., 0.],
                [-1., -1.],
                [1., 1.]
            ])
            b = np.array([0., 0., 0., M, M])
            cx = np.array([1., 1., 1., 0., 0.])
            w = -cx * x[0] + A @ y - b
            return w.reshape((5, 1))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return y[1]**2
            elif keyxy == 'y':
                return np.array([0, 2 * x[0] * y[1]])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([0, 2 * y[1]])
            elif keyxy == 'yy':
                return np.array([[0, 0], [0, 2 * x[0]]])

        elif keyf == 'G':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.array([0, 0])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return np.array([1, 0])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return -np.array([1, 1, 1, 0, 0]).reshape((5, 1))
            elif keyxy == 'y':
                return np.array([
                    [0, 0],
                    [-1, 0],
                    [1, 0],
                    [-1, -1],
                    [1, 1]
                ])
            elif keyxy == 'xx':
                return np.zeros((5, 1))
            elif keyxy == 'xy':
                return np.zeros((10, 1))  # 5 constraints × 2 variables
            elif keyxy == 'yy':
                return np.zeros((10, 2))  # 5 × 2 rows for second derivatives wrt y

