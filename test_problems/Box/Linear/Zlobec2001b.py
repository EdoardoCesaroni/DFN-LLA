import numpy as np

def Zlobec2001b(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the Zlobec2001b problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 2, 4]
    """

    if keyf == 'dim':   
        return np.array([1, 1, 2, 4])
    
    if keyxy is None:
        if keyf == 'F':
            return x + y
        elif keyf == 'G':
            return np.array([[0, 1]])
        elif keyf == 'f':
            return -y
        elif keyf == 'g':
            return np.array([-y, y - 1, -x * y, x * y]).reshape(-1, 1)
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
                return np.array([-1, 1]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([0, 0]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 1))
        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return -1
            elif keyxy in ['xx', 'xy', 'yy']:
                return 0
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0, -y, y]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([-1, 1, -x, x]).reshape(-1, 1)
            elif keyxy == 'xx':
                return np.zeros((4, 1))
            elif keyxy == 'xy':
                return np.array([0, 0, -1, 1]).reshape(-1, 1)
            elif keyxy == 'yy':
                return np.zeros((4, 1))

