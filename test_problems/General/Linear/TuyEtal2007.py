import numpy as np

def TuyEtal2007(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the TuyEtal2007 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 2, 3]
    """
    if keyf == 'dim':
        return np.array([1, 1, 2, 3])
    
    if keyxy is None:
        if keyf == 'F':
            return x**2 + y**2
        elif keyf == 'G':
            if keyG is None:
                return np.array([-x[0], -y[0]]).reshape(-1, 1)
            elif keyG == 'general':
                return np.array([-y[0]]).reshape(-1, 1)
            elif keyG == 'box':
                return np.array([[0,np.inf]])
        elif keyf == 'f':
            return -y
        elif keyf == 'g':
            return np.array([[3, 1], [1, 1], [1, 3]], dtype=np.double) @ np.array([x[0], y[0]]).reshape(-1,1) - np.array([15, 7, 15], dtype=np.double).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x
            elif keyxy == 'y':
                return 2 * y
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 0]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([0, -1]).reshape(-1, 1)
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
                return np.array([3, 1, 1]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([1, 1, 3]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((3, 1))


