import numpy as np

def DempeLohse2011Ex31b(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the DempeLohse2011Ex31b problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [3 3 0 5]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [3,3,0,5]
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            return np.sum((x - np.array([0.5, 0.5, 0])) ** 2) - np.dot(np.array([3, 3, 6]), y)
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return np.sum(x * y)
        elif keyf == 'g':
            
            return np.array([
                np.dot(np.array([1, 1, 1]), y) - 2, 
                np.dot(np.array([-1, 1, 0]), y),  
                -y[0],  
                -y[1],
                -y[2]
            ])
    
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x - np.array([1, 1, 0])
            elif keyxy == 'y':
                return np.array([-3, -3, -6])
            elif keyxy == 'xx':
                return 2 * np.eye(3)
            elif keyxy == 'xy':
                return np.zeros(3)
            elif keyxy == 'yy':
                return np.zeros(3)
        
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
                return np.zeros(3)
            elif keyxy == 'xy':
                return np.eye(3)
            elif keyxy == 'yy':
                return np.zeros(3)
        
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((5, 3))
            elif keyxy == 'y':
                return np.array([[1, 1, 1], [-1, 1, 0], [-np.eye(3)]] )
            elif keyxy == 'xx':
                return np.zeros((15, 3))
            elif keyxy == 'xy':
                return np.zeros((15, 3))
            elif keyxy == 'yy':
                return np.zeros((15, 3))
