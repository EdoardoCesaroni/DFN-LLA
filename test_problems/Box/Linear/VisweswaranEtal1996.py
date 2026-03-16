import numpy as np

def VisweswaranEtal1996(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining VisweswaranEtal1996 problem 
    and their first and second order derivatives.
    
    [dim_x dim_y dim_G dim_g] = [1 1 1 5]
    """
    if keyf == 'dim':
        return 1, 1, 1, 5
    
    if keyxy is None:
        if keyf == 'F':
            return x[0] + y[0]
        
        elif keyf == 'G':
            return np.array([[0,np.inf]]) 
        
        elif keyf == 'f':
            return -5 * x[0] - y[0]
        
        elif keyf == 'g':
            g = np.array([-x[0] - 0.5 * y[0] + 2, 
                          -0.25 * x[0] + y[0] - 2, 
                          x[0] + 0.5 * y[0] - 8, 
                          x[0] - 2 * y[0] - 2, 
                          -y[0]])
            return g.reshape((5, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return 1
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'G':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return 0
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'f':
            if keyxy == 'x':
                return -5
            elif keyxy == 'y':
                return -1
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([-1, -0.25, 1, 1, 0])
            elif keyxy == 'y':
                return np.array([-0.5, 1, 0.5, -2, -1])
            elif keyxy == 'xx':
                return np.zeros((5, 1))
            elif keyxy == 'xy':
                return np.zeros((5, 1))
            elif keyxy == 'yy':
                return np.zeros((5, 1))

