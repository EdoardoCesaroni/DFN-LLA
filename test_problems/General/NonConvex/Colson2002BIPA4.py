import numpy as np

def Colson2002BIPA4(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the Colson2002BIPA4 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 2 2]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [1,1,2,2]
        return dim_x, dim_y, dim_G, dim_g 

    if keyxy is None:
        if keyf == 'F':
            return x**2 + (y - 10)**2
        elif keyf == 'G':
            if keyG == None:
                return np.array([x + 2 * y - 6, -x]).reshape(-1,1)
            
            elif keyG == 'general':
                return np.array([x + 2 * y - 6]).reshape(-1,1)

            elif keyG == 'box':
                return np.array([[0,np.inf]])
        elif keyf == 'f':
            return x**3 + 2 * y**3 + x - 2 * y - x**2
        elif keyf == 'g':
            return np.array([-x + 2 * y - 3, -y])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x
            elif keyxy == 'y':
                return 2 * (y - 10)
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([1, -1])
            elif keyxy == 'y':
                return np.array([2, 0])
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros(2)
        elif keyf == 'f':
            if keyxy == 'x':
                return 3 * x**2 + 1 - 2 * x
            elif keyxy == 'y':
                return 6 * y**2 - 2
            elif keyxy == 'xx':
                return 6 * x - 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 12 * y
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([-1, 0])
            elif keyxy == 'y':
                return np.array([2, -1])
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros(2)
