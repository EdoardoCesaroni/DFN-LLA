import numpy as np

def MorganPatrone2006b(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the MorganPatrone2006b problem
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
            return np.array([-x - 0.5, x - 0.5, -y - 1, y - 1]).reshape(4, 1)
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



def fxy(x, y, keyxy=None):
    """
    Helper function for MorganPatrone2006b.
    """
    if keyxy is None:
        if -0.51 < x <= -0.25:
            return (x + 0.25) * y
        elif -0.25 < x < 0.25:
            return 0
        elif 0.25 <= x < 0.51:
            return (x - 0.25) * y
        else:
            return 10**10
    else:
        if -0.51 < x <= -0.25:
            if keyxy == 'x':
                return y
            elif keyxy == 'y':
                return x + 0.25
            elif keyxy in ['xx', 'yy']:
                return 0
            elif keyxy == 'xy':
                return 1
        elif 0.25 <= x < 0.51:
            if keyxy == 'x':
                return y
            elif keyxy == 'y':
                return x - 0.25
            elif keyxy in ['xx', 'yy']:
                return 0
            elif keyxy == 'xy':
                return 1
        else:
            return 0

