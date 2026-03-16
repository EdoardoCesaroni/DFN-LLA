import numpy as np

def DempeFranke2011Ex41(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the DempeFranke2011Ex41 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 4 4]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [2,2,4,4]
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            return x[0] + np.dot(y, y)
        elif keyf == 'G':
            return np.array([[-1,1], 
                             [-1,1]
                             ])
        elif keyf == 'f':
            return np.dot(x, y)
        elif keyf == 'g':
            return np.array([-2 * y[0] + y[1], y[0] - 2,  y[1] - 2, -y[1]])
    
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([1, 0])
            elif keyxy == 'y':
                return 2 * y
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return 2 * np.eye(2)
        
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
            elif keyxy == 'y':
                return np.zeros((4, 2))
            elif keyxy == 'xx':
                return np.zeros((8, 2))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))
        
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
                return 2 * np.eye(2)
        
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((4, 2))
            elif keyxy == 'y':
                return np.array([[-2, 1], [1, 0], [0, 1], [0, -1]])
            elif keyxy == 'xx':
                return np.zeros((8, 2))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))
