import numpy as np

def DempeLohse2011Ex31a(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the DempeLohse2011Ex31a problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 0 4]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = 2, 2, 0, 4
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            return np.sum((x - 0.5) ** 2) - np.dot(np.array([3, 3]), y)
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return np.sum(x * y)
        elif keyf == 'g':
            return np.array([np.sum(y) - 2, -y[0] + y[1], -y[0], -y[1]])
    
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x - np.array([1, 1])
            elif keyxy == 'y':
                return np.array([-3, -3])
            elif keyxy == 'xx':
                return 2 * np.eye(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros(2)
        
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
                return y
            elif keyxy == 'y':
                return x
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.eye(2)
            elif keyxy == 'yy':
                return np.zeros(2)
        
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((4, 2))
            elif keyxy == 'y':
                return np.array([[1, 1], [-1, 1], [-np.eye(2)]])
            elif keyxy == 'xx':
                return np.zeros((8, 2))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))
