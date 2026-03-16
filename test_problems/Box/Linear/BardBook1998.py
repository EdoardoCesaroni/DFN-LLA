import numpy as np

def BardBook1998(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the BardBook1998 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 4 7]
    """
    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [2,2,4,7]
        return dim_x, dim_y, dim_G, dim_g 


    if keyxy is None:
        if keyf == 'F':
            return np.sum((y - x + 20) ** 2)
        elif keyf == 'G':
            return np.array([
                [0,50],           
                [0,50]                   
            ])
        elif keyf == 'f':
            return 2 * x[0] + 2 * x[1] - 3 * y[0] - 3 * y[1] - 60
        elif keyf == 'g':
            return np.array([
                [x[0] + x[1] + y[0] - 2 * y[1] - 40],   
                [2 * y[0] - x[0] + 10],                
                [2 * y[1] - x[1] + 10],                
                [y[0] - 20],                           
                [y[1] - 20],                           
                [-y[0] - 10],                          
                [-y[1] - 10]                           
            ])
        
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -2 * (y - x + 20)
            elif keyxy == 'y':
                return 2 * (y - x + 20)
            elif keyxy == 'xx':
                return 2 * np.eye(2)
            elif keyxy == 'xy':
                return -2 * np.eye(2)
            elif keyxy == 'yy':
                return 2 * np.eye(2)
        elif keyf == 'G':
            if keyxy == 'x':
                return np.vstack([np.eye(2), -np.eye(2)])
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
                return np.array([2, 2])
            elif keyxy == 'y':
                return np.array([-3, -3])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'g':
            if keyxy == 'x':
                return np.vstack([
                    np.array([[1, 1]]),
                    -np.eye(2),
                    np.zeros((4, 2))
                ])
            elif keyxy == 'y':
                return np.vstack([
                    np.array([[1, -2]]),
                    2 * np.eye(2),
                    np.eye(2),
                    -np.eye(2)
                ])
            elif keyxy == 'xx':
                return np.zeros((14, 2))
            elif keyxy == 'xy':
                return np.zeros((14, 2))
            elif keyxy == 'yy':
                return np.zeros((14, 2))
