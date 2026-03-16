import numpy as np

def AnandalinghamWhite1990(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining AnandalinghamWhite1990 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 1 6] 
    """

    if keyxy is None:
        if keyf == 'dim':
            return 1, 1, 1, 6

        elif keyf == 'F':
            return -x[0] - 3 * y[0]
        
        elif keyf == 'G':
            return np.array([[0,np.inf]]) 
        
        elif keyf == 'f':
            return -x[0] + 3 * y[0]
        
        elif keyf == 'g':
            g1 = -x[0] - 2 * y[0] + 10
            g2 =  x[0] - 2 * y[0] - 6
            g3 =  2 * x[0] - y[0] - 21
            g4 =  x[0] + 2 * y[0] - 38
            g5 = -x[0] + 2 * y[0] - 18
            g6 = -y[0]
            return np.array([[g1], [g2], [g3], [g4], [g5], [g6]])  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return -3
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
                return -1
            elif keyxy == 'y':
                return 3
            elif keyxy in ['xx', 'xy', 'yy']:
                return 0

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[-1], [1], [2], [1], [-1], [0]])  # (dim_g, 1)
            elif keyxy == 'y':
                return np.array([[-2], [-2], [-1], [2], [2], [-1]])  # (dim_g, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((6, 1))  # (dim_g, 1)
