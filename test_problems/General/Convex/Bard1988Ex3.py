import numpy as np

def Bard1988Ex3(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the Bard1988Ex3 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 3 4]
    """
    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [2,2,3,4]
        return dim_x, dim_y, dim_G, dim_g 

    if keyxy is None:
        if keyf == 'F':
            return -x[0]**2 - 3 * x[1] - 4 * y[0] + y[1]**2
        elif keyf == 'G':
            if keyG == None:
                return np.array([x[0]**2 + 2 * x[1] - 4, 
                             -x[0], 
                             -x[1]
                             ]).reshape(-1,1)
            elif keyG == 'general':
                return np.array([x[0]**2 + 2 * x[1] - 4]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([[0,np.inf], 
                            [0,np.inf]])
            
        elif keyf == 'f':
            return 2 * x[0]**2 + y[0]**2 - 5 * y[1]
        elif keyf == 'g':
            return np.array([
                -x[0]**2 + 2 * x[0] - x[1]**2 + 2 * y[0] - y[1] - 3,
                -x[1] - 3 * y[0] + 4 * y[1] + 4,
                -y[0],
                -y[1]
            ]).reshape(-1,1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([-2 * x[0], -3])
            elif keyxy == 'y':
                return np.array([-4, 2 * y[1]])
            elif keyxy == 'xx':
                return np.array([[-2, 0], [0, 0]])
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.array([[0, 0], [0, 2]])
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([
                    [2 * x[0], 2],
                    [-1, 0],
                    [0, -1]
                ])
            elif keyxy == 'y':
                return np.zeros((3, 2))
            elif keyxy == 'xx':
                hess = np.zeros((6, 2))
                hess[0, 0] = 2
                return hess
            elif keyxy == 'xy':
                return np.zeros((6, 2))
            elif keyxy == 'yy':
                return np.zeros((6, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([4 * x[0], 0])
            elif keyxy == 'y':
                return np.array([2 * y[0], -5])
            elif keyxy == 'xx':
                return np.array([[4, 0], [0, 0]])
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.array([[2, 0], [0, 0]])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([
                    [-2 * x[0] + 2, -2 * x[1]],
                    [0, -1],
                    [0, 0],
                    [0, 0]
                ])
            elif keyxy == 'y':
                return np.array([
                    [2, -1],
                    [-3, 4],
                    [-1, 0],
                    [0, -1]
                ])
            elif keyxy == 'xx':
                return np.vstack([-2 * np.eye(2), np.zeros((6, 2))])
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))
