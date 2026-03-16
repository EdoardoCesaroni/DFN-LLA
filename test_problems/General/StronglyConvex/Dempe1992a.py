import numpy as np

def Dempe1992a(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the Dempe1992a problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 1 2]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [2,2,1,2]
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            return y[1]
        elif keyf == 'G':
            if keyG == None:
                return np.array([np.sum((x + np.array([0, 1]))**2) - 1]).reshape(-1,1)
            
            elif keyG == 'general':
                return np.array([np.sum((x + np.array([0, 1]))**2) - 1]).reshape(-1,1)

            elif keyG == 'box':
                return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))

        elif keyf == 'f':
            return 0.5 * np.sum((y - np.array([1, 0]))**2)
        elif keyf == 'g':
            return np.array([y[0] + y[1] * x[0] + x[1], y[0]])
    
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([0, 1])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        
        elif keyf == 'G':
            if keyxy == 'x':
                return 2 * (x + np.array([0, 1]))
            elif keyxy == 'y':
                return np.zeros((1, 2))
            elif keyxy == 'xx':
                return 2 * np.eye(2)
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        
        elif keyf == 'f':
            if keyxy == 'x':
                return np.zeros((2, 1))
            elif keyxy == 'y':
                return y - np.array([1, 0])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.eye(2)
        
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[y[1], 1], [0, 0]])
            elif keyxy == 'y':
                return np.array([[1, x[0]], [1, 0]])
            elif keyxy == 'xx':
                return np.zeros((4, 2))
            elif keyxy == 'xy':
                return np.array([[0, 0], [1, 0], [0, 0], [0, 0]])
            elif keyxy == 'yy':
                return np.zeros((4, 2))

