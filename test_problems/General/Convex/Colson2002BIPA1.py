import numpy as np

def Colson2002BIPA1(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the Colson2002BIPA1 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 3 3]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [1,1,3,3]
        return dim_x, dim_y, dim_G, dim_g 

    if keyxy is None:
        if keyf == 'F':
            return (10 - x)**3 + (10 - y)**3
        elif keyf == 'G':
            if keyG == None:
                return np.array([x - 5, -x + y, -x]).reshape(-1,1)
            elif keyG == 'general':
                return np.array([-x + y]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([[0,5]])
            
        elif keyf == 'f':
            return (x + 2 * y - 15)**4
        elif keyf == 'g':
            return np.array([x + y - 20, y - 20, -y])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -3 * (10 - x)**2
            elif keyxy == 'y':
                return -3 * (10 - y)**2
            elif keyxy == 'xx':
                return 6 * (10 - x)
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 6 * (10 - y)
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([1, -1, -1])
            elif keyxy == 'y':
                return np.array([0, 1, 0])
            elif keyxy == 'xx':
                return np.zeros(3)
            elif keyxy == 'xy':
                return np.zeros(3)
            elif keyxy == 'yy':
                return np.zeros(3)
        elif keyf == 'f':
            if keyxy == 'x':
                return 4 * (x + 2 * y - 15)**3
            elif keyxy == 'y':
                return 8 * (x + 2 * y - 15)**3
            elif keyxy == 'xx':
                return 12 * (x + 2 * y - 15)**2
            elif keyxy == 'xy':
                return 24 * (x + 2 * y - 15)**2
            elif keyxy == 'yy':
                return 48 * (x + 2 * y - 15)**2
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([1, 0, 0])
            elif keyxy == 'y':
                return np.array([1, 1, -1])
            elif keyxy == 'xx':
                return np.zeros(3)
            elif keyxy == 'xy':
                return np.zeros(3)
            elif keyxy == 'yy':
                return np.zeros(3)
