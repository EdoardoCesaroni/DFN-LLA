import numpy as np

def Bard1984a(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining Bard1984a problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 1 5] 
    """

    if keyxy is None:
        if keyf == 'dim':
            return 1, 1, 1, 5

        elif keyf == 'F':
            return x[0] + y[0]

        elif keyf == 'G':
            return np.array([[0,np.inf]])   # (dim_G, 1)

        elif keyf == 'f':
            return -5 * x[0] - y[0]

        elif keyf == 'g':
            g1 = -x[0] - 0.5 * y[0] + 2
            g2 = -0.25 * x[0] + y[0] - 2
            g3 = x[0] + 0.5 * y[0] - 8
            g4 = x[0] - 2 * y[0] - 4
            g5 = -y[0]
            return np.array([[g1], [g2], [g3], [g4], [g5]])  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return 1
            elif keyxy in ['xx', 'xy', 'yy']:
                return 0

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1])
            elif keyxy == 'y':
                return np.array([0])
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.array([0])

        elif keyf == 'f':
            if keyxy == 'x':
                return -5
            elif keyxy == 'y':
                return -1
            elif keyxy in ['xx', 'xy', 'yy']:
                return 0

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[-1], [-0.25], [1], [1], [0]])  # (dim_g, 1)
            elif keyxy == 'y':
                return np.array([[-0.5], [1], [0.5], [-2], [-1]])  # (dim_g, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((5, 1))  # (dim_g, 1)
