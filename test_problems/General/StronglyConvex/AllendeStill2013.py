import numpy as np

def AllendeStill2013(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the AllendeStill2013 problem 
    and their first and second order derivatives.

    [dim_x, dim_y, dim_G, dim_g] = [2, 2, 5, 2]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [2,2,5,2]
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            return (x[0] - 1) ** 2 + (x[1] - 1) ** 2 + y.T @ y
        elif keyf == 'G':
            if keyG is None:
                return np.array([
                [-x[0]],      
                [-x[1]],      
                [x[0] - 2],      
                [-y[0]],      
                [-y[1]]       
                    ])
            elif keyG == 'general':
                return np.array([
                  [-y[0]],      
                    [-y[1]]       
                    ])
            elif keyG == 'box':
                return np.array([
                    [0,2],      
                    [0,np.inf]])

        elif keyf == 'f':
            return y.T @ y - 2 * x.T @ y
        elif keyf == 'g':
            return np.array([
                [(y[0] - 1)**2 - 0.25],   
                [(y[1] - 1)**2 - 0.25]    
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([2 * x[0] - 2, 2 * x[1] - 2])
            elif keyxy == 'y':
                return 2 * y
            elif keyxy == 'xx':
                return np.array([[2, 0], [0, 2]])
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return 2 * np.eye(2)
        
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[-1,  0],
                                 [ 0, -1],
                                 [ 1,  0],
                                 [ 0,  0],
                                 [ 0,  0]])
            elif keyxy == 'y':
                return np.array([[ 0,  0],
                                 [ 0,  0],
                                 [ 0,  0],
                                 [-1,  0],
                                 [ 0, -1]])
            elif keyxy in {'xx', 'xy', 'yy'}:
                return np.zeros((10, 2))

        elif keyf == 'f':
            if keyxy == 'x':
                return -2 * y
            elif keyxy == 'y':
                return 2 * (y - x)
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return -2 * np.eye(2)
            elif keyxy == 'yy':
                return 2 * np.eye(2)

        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((2, 2))
            elif keyxy == 'y':
                return 2 * np.diag(y - 1)
            elif keyxy == 'xx':
                return np.zeros((4, 2))
            elif keyxy == 'xy':
                return np.zeros((4, 2))
            elif keyxy == 'yy':
                return np.array([[2, 0], 
                                 [0, 0], 
                                 [0, 0], 
                                 [0, 2]])

    return None
