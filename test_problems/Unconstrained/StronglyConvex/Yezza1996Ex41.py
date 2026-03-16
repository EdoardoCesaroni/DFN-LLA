import numpy as np

def Yezza1996Ex41(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the Yezza1996Ex41 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 0, 2]
    """
    if keyf == 'dim':
        return np.array([1, 1, 0, 2])
    
    if keyxy is None:
        if keyf == 'F':
            return 0.5 * (y - 2)**2 + 0.5 * (x - y - 2)**2
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return 0.5 * y**2 + x - y
        elif keyf == 'g':
            return np.array([-y, y - x]).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return x - y - 2
            elif keyxy == 'y':
                return 2 * y - x
            elif keyxy == 'xx':
                return 1
            elif keyxy == 'xy':
                return -1
            elif keyxy == 'yy':
                return 2
        elif keyf == 'G':
            return np.array([])  # Empty array for all cases
        elif keyf == 'f':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return y - 1
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 1
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, -1]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([-1, 1]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 1))


