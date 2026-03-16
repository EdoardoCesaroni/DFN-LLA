import numpy as np

def Zlobec2001a(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the Zlobec2001a problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 2, 0, 3]
    """
    if keyf == 'dim':
        return np.array([1, 2, 0, 3])
    
    if keyxy is None:
        if keyf == 'F':
            return -y[0] / x[0]
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # Empty array
        elif keyf == 'f':
            return np.array([-1, -1]) @ y
        elif keyf == 'g':
            return np.array([-1 + y[0] + x[0] * y[1], -y[0], -y[1]]).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return y[0] / (x[0]**2)
            elif keyxy == 'y':
                return np.array([-1 / x[0], 0]).reshape(-1, 1)
            elif keyxy == 'xx':
                return -2 * y[0] / (x[0]**3)
            elif keyxy == 'xy':
                return np.array([1 / (x[0]**2), 0]).reshape(-1, 1)
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'G':
            return np.array([])  # Empty array for all cases
        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return np.array([-1, -1]).reshape(-1, 1)
            elif keyxy == 'xx':
                return np.zeros((1, 1))
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([y[1], 0, 0]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([[1, x[0]], [-1, 0], [0, -1]])
            elif keyxy == 'xx':
                return np.zeros((3, 1))
            elif keyxy == 'xy':
                w = np.zeros((6, 1))
                w[1, 0] = 1
                return w
            elif keyxy == 'yy':
                return np.zeros((6, 2))


