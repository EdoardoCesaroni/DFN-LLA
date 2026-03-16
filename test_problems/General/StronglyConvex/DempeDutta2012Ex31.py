import numpy as np

def DempeDutta2012Ex31(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the DempeDutta2012Ex31 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 4 2]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [2,2,4,2]
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            return -y[1]
        elif keyf == 'G':
            if keyG == None:
                return np.array([-x[0],-x[1], y[0] * y[1], -y[0] * y[1]]).reshape(-1,1)
            elif keyG == 'general':
                return np.array([y[0] * y[1], -y[0] * y[1]]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([[0,np.inf],[0,np.inf]])
        elif keyf == 'f':
            return np.sum((y + np.array([0, 1]))**2)
        elif keyf == 'g':
            return np.array([(y[0] - x[0])**2 + (y[1] - x[0] - 1)**2 - 1,
                             (y[0] + x[1])**2 + (y[1] - x[1] - 1)**2 - 1])
    
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([0, -1])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[-1, 0], [0, 0], [0, 0]])  # 2x2 block structure
            elif keyxy == 'y':
                return np.array([[0, 0], [y[1], y[0]], [-y[1], -y[0]]])
            elif keyxy == 'xx':
                return np.zeros((8, 2))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.array([[0, 0], [0, 1], [1, 0], [0, -1], [-1, 0]])
        
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return 2 * (y + np.array([0, 1]))
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return 2 * np.eye(2)
        
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[-2 * (y[0] - x[0]) - 2 * (y[1] - x[0] - 1), 0],
                                 [0, 2 * (y[0] + x[1]) - 2 * (y[1] - x[1] - 1)]])
            elif keyxy == 'y':
                return np.array([[2 * (y[0] - x[0]), 2 * (y[1] - x[0] - 1)],
                                 [2 * (y[0] + x[1]), 2 * (y[1] - x[1] - 1)]])
            elif keyxy == 'xx':
                return np.array([[4, 0], [0, 0], [0, 0], [0, 4]])
            elif keyxy == 'xy':
                return np.array([[-2, 0], [-2, 0], [0, 2], [0, -2]])
            elif keyxy == 'yy':
                return np.array([[2, 0], [0, 2], [2, 0], [0, 2]])
