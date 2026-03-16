import numpy as np

def MorganPatrone2006c(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the MorganPatrone2006c problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 0, 4]
    """

    if keyf == 'dim':
        return [1, 1, 0, 4]

    if keyxy is None:
        if keyf == 'F':
            return -(x + y)
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # Empty array
        elif keyf == 'f':
            return fxy(x, y)
        elif keyf == 'g':
            return np.array([-x - 2, x - 2, -y - 1, y - 1]).reshape(4, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return -1
            elif keyxy in ['xx', 'xy', 'yy']:
                return 0
        elif keyf == 'G':
            return np.array([])  # Empty array for all cases
        elif keyf == 'f':
            return fxy(x, y, keyxy)
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([-1, 1, 0, 0]).reshape(4, 1)
            elif keyxy == 'y':
                return np.array([0, 0, -1, 1]).reshape(4, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((4, 1))
            elif keyxy in ['yxx', 'yxy', 'yyy']:
                return np.array([])  # Empty array
 

def fxy(x, y, keyxy=None):
    """
    Helper function for MorganPatrone2006c.
    """
    if keyxy is None:
        if 7 / 4 <= x <= 2.1:
            return (x - 7 / 4) * y
        elif -7 / 4 < x < 7 / 4:
            return 0
        elif -2.1 < x <= -7 / 4:
            return (x + 7 / 4) * y
        else:
            return 10**10
    else:
        if 7 / 4 <= x <= 2.1:
            if keyxy == 'x':
                return y
            elif keyxy == 'y':
                return x - 7 / 4
            elif keyxy in ['xx', 'yy']:
                return 0
            elif keyxy == 'xy':
                return 1
        elif -2.1 < x <= -7 / 4:
            if keyxy == 'x':
                return y
            elif keyxy == 'y':
                return x + 7 / 4
            elif keyxy in ['xx', 'yy']:
                return 0
            elif keyxy == 'xy':
                return 1
        else:
            if keyxy in ['x', 'y', 'xx', 'xy', 'yy']:
                return 0
    
