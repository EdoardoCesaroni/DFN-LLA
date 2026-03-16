import numpy as np

def DempeDutta2012Ex24(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the DempeDutta2012Ex24 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 0 1]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = 1,1,0,1
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            return (x - 1)**2 + y**2
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # Empty array in Python for empty return
        elif keyf == 'f':
            return x**2 * y
        elif keyf == 'g':
            return y**2
    
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x - 1)
            elif keyxy == 'y':
                return 2 * y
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
                return 2 * x * y
            elif keyxy == 'y':
                return x**2
            elif keyxy == 'xx':
                return 2 * y
            elif keyxy == 'xy':
                return 2 * x
            elif keyxy == 'yy':
                return 0
        
        elif keyf == 'g':
            if keyxy == 'x':
                return 0  # Equivalent to [0; 0] in MATLAB
            elif keyxy == 'y':
                return 2 * y  # Equivalent to [1; -1] in MATLAB
            elif keyxy == 'xx':
                return 0  # Equivalent to [0; 0] in MATLAB
            elif keyxy == 'xy':
                return 0  # Equivalent to [0; 0] in MATLAB
            elif keyxy == 'yy':
                return 2  # Equivalent to [0; 0] in MATLAB
