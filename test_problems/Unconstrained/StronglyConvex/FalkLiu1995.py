import numpy as np

def FalkLiu1995(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the FalkLiu1995 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 0 4]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [2,2,0,4]
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            return np.sum((x - 1.5) ** 2 + y ** 2) - 4.5
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return np.sum((y - x) ** 2)
        elif keyf == 'g':
             return np.array([-y[0] + 0.5,-y[1] + 0.5, y[0] - 1.5, y[1] - 1.5])
    
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x - 3
            elif keyxy == 'y':
                return 2 * y
            elif keyxy == 'xx':
                return 2 * np.eye(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return 2 * np.eye(2)
        
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([])
            elif keyxy == 'y':
                return np.array([])
            elif keyxy == 'xx':
                return np.array([])
            elif keyxy == 'xy':
                return np.array([])
            elif keyxy == 'yy':
                return np.array([])
        
        elif keyf == 'f':
            if keyxy == 'x':
                return 2 * (x - y)
            elif keyxy == 'y':
                return 2 * (y - x)
            elif keyxy == 'xx':
                return 2 * np.eye(2)
            elif keyxy == 'xy':
                return -2 * np.eye(2)
            elif keyxy == 'yy':
                return 2 * np.eye(2)
        
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((4, 2))
            elif keyxy == 'y':
                return np.vstack([-np.eye(2), np.eye(2)])
            elif keyxy == 'xx':
                return np.zeros((8, 2))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))
