import numpy as np

def PaulaviciusAdjiman2017b(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the PaulaviciusAdjiman2017b problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 4, 2]
    """
    if keyf == 'dim':
        return [1, 1, 4, 2]
    
    if keyxy is None:
        if keyf == 'F':
            return x + y
        elif keyf == 'G': 
            if keyG == None:
                return np.array([-x - 1, x - 1, -y - 1, y - 1]).reshape(-1, 1)
            
            elif keyG == 'general':
                return np.array([-y - 1, y - 1]).reshape(-1, 1)

            elif keyG == 'box':
                return np.hstack((-1*np.ones((len(x),1)),np.ones((len(x),1))))
        elif keyf == 'f':
            return 0.5 * x * y**2 - (x**3) * y
        elif keyf == 'g':
            return np.array([-y - 1, y - 1]).reshape(-1, 1)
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
                return np.array([-1, 1, 0, 0]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([0, 0, -1, 1]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((4, 1))
        elif keyf == 'f':
            if keyxy == 'x':
                return 0.5 * y**2 - 3 * (x**2) * y
            elif keyxy == 'y':
                return x * y - x**3
            elif keyxy == 'xx':
                return -6 * x * y
            elif keyxy == 'xy':
                return y - 3 * x**2
            elif keyxy == 'yy':
                return x
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([-1, 1]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 1))


