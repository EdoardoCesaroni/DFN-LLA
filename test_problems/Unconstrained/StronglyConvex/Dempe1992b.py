import numpy as np

def Dempe1992b(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the Dempe1992b problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 0 1]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [1,1,0,1]
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            return (x - 3.5)**2 + (y + 4)**2
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # Empty array in Python for empty return
        elif keyf == 'f':
            return (y - 3)**2
        elif keyf == 'g':
            return y**2 - x
    
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x - 3.5)
            elif keyxy == 'y':
                return 2 * (y + 4)
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
        
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([])  # Empty array for the 'x' case
            elif keyxy == 'y':
                return np.array([])  # Empty array for the 'y' case
            elif keyxy == 'xx':
                return np.array([])  # Empty array for 'xx'
            elif keyxy == 'xy':
                return np.array([])  # Empty array for 'xy'
            elif keyxy == 'yy':
                return np.array([])  # Empty array for 'yy'
        
        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return 2 * (y - 3)
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
        
        elif keyf == 'g':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return 2 * y
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
