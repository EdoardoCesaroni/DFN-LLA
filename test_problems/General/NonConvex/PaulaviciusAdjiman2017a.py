import numpy as np

def PaulaviciusAdjiman2017a(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the PaulaviciusAdjiman2017a problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 4, 2]
    """
    if keyf == 'dim':
        return [1, 1, 4, 2]
    
    if keyxy is None:
        if keyf == 'F':
            return x**2 + y**2
        elif keyf == 'G':
            if keyG == None:
                return np.array([-x - 1, x - 1, -y - 1, y - 1]).reshape(-1, 1)
            
            elif keyG == 'general':
                return np.array([-y - 1, y - 1]).reshape(-1, 1)

            elif keyG == 'box':
                return np.hstack((-1*np.ones((len(x),1)),np.ones((len(x),1))))
            
        elif keyf == 'f':
            return x * y**2 - y**4 / 2
        elif keyf == 'g':
            return np.array([-y - 1, y - 1]).reshape(-1, 1)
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
                return np.array([-1, 1, 0, 0]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([0, 0, -1, 1]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((4, 1))
        elif keyf == 'f':
            if keyxy == 'x':
                return y**2
            elif keyxy == 'y':
                return 2 * x * y - 2 * y**3
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 2 * y
            elif keyxy == 'yy':
                return 2 * x - 6 * y**2
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([-1, 1]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 1))
    