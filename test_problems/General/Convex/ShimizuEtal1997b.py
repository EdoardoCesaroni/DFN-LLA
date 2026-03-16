import numpy as np

def ShimizuEtal1997b(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the ShimizuEtal1997b problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 2, 2]
    """
    if keyf == 'dim':
        return np.array([1, 1, 2, 2])
    
    if keyxy is None:
        if keyf == 'F':
            return 16 * x**2 + 9 * y**2
        elif keyf == 'G':
            if keyG == None:
                return np.array([-x, -4 * x + y]).reshape(-1, 1)

            elif keyG == 'general':
                return np.array([-4 * x + y]).reshape(-1, 1)

            elif keyG == 'box':
                return np.array([[0,np.inf]])
        elif keyf == 'f':
            return (x + y - 20)**4
        elif keyf == 'g':
            return np.array([-y, 4 * x + y - 50]).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 32 * x
            elif keyxy == 'y':
                return 18 * y
            elif keyxy == 'xx':
                return 32
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 18
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, -4]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([0, 1]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 1))
        elif keyf == 'f':
            if keyxy == 'x':
                return 4 * (x + y - 20)**3
            elif keyxy == 'y':
                return 4 * (x + y - 20)**3
            elif keyxy == 'xx':
                return 12 * (x + y - 20)**2
            elif keyxy == 'xy':
                return 12 * (x + y - 20)**2
            elif keyxy == 'yy':
                return 12 * (x + y - 20)**2
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 4]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([-1, 1]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 1))



