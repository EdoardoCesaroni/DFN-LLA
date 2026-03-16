import numpy as np

def Colson2002BIPA3(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the Colson2002BIPA3 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 2 2]
    """
    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [1,1,2,2]
        return dim_x, dim_y, dim_G, dim_g 

    if keyxy is None:
        if keyf == 'F':
            return (x - 5)**4 + (2 * y + 1)**4
        elif keyf == 'G':
            if keyG == None:
                return np.array([x + y - 4, -x]).reshape(-1,1)
            elif keyG == 'general':
                return np.array([x + y - 4]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([[0,np.inf]])
        elif keyf == 'f':
            return np.exp(-x + y) + x**2 + 2 * x * y + y**2 + 2 * x + 6 * y
        elif keyf == 'g':
            return np.array([-x + y - 2, -y])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 4 * (x - 5)**3
            elif keyxy == 'y':
                return 8 * (2 * y + 1)**3
            elif keyxy == 'xx':
                return 12 * (x - 5)**2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 48 * (2 * y + 1)**2
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([1, -1])
            elif keyxy == 'y':
                return np.array([1, 0])
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros(2)
        elif keyf == 'f':
            if keyxy == 'x':
                return -np.exp(-x + y) + 2 * x + 2 * y + 2
            elif keyxy == 'y':
                return np.exp(-x + y) + 2 * x + 2 * y + 6
            elif keyxy == 'xx':
                return np.exp(-x + y) + 2
            elif keyxy == 'xy':
                return -np.exp(-x + y) + 2
            elif keyxy == 'yy':
                return np.exp(-x + y) + 2
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([-1, 0])
            elif keyxy == 'y':
                return np.array([1, -1])
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros(2)
