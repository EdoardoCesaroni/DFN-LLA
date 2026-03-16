import numpy as np

def SahinCiric1998Ex2(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the SahinCiric1998Ex2 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 2, 3]
    """
    if keyf == 'dim':
        return np.array([1, 1, 2, 3])
    if keyxy is None:
        if keyf == 'F':
            return (x - 3)**2 + (y - 2)**2
        elif keyf == 'G':
            return np.array([[0,8]]) 
        elif keyf == 'f':
            return (y - 5)**2
        elif keyf == 'g':
            return np.array([-2 * x + y - 1, x - 2 * y + 2, x + 2 * y - 14]).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x - 3)
            elif keyxy == 'y':
                return 2 * (y - 2)
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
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
                return 2 * (y - 5)
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([-2, 1, 1]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([1, -2, 2]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((3, 1))


