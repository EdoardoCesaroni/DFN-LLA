import numpy as np

def DempeEtal2012(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the DempeEtal2012 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 2 2]
    """
    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [1,1,2,2]
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            return x
        elif keyf == 'G':
            return np.array([[-1,1]])
        elif keyf == 'f':
            return x * y
        elif keyf == 'g':
            return np.array([-y, y - 1])
    
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return 0
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0
        
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1])
            elif keyxy == 'y':
                return np.zeros(2)
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros(2)
        
        elif keyf == 'f':
            if keyxy == 'x':
                return y
            elif keyxy == 'y':
                return x
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 1
            elif keyxy == 'yy':
                return 0
        
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([-1, 1])
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros(2)
