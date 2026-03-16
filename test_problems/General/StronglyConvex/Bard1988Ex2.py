import numpy as np

def Bard1988Ex2(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the Bard1988Ex2 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [4 4 9 12]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [4,4,9,12]
        return dim_x, dim_y, dim_G, dim_g 
    
    if keyxy is None:
        if keyf == 'F':
            a = np.array([1, 0, 1, 0])
            b = np.array([0, 1, 0, 1])
            return -(200 - a @ y) * (a @ y) - (160 - b @ y) * (b @ y)
        elif keyf == 'G':
            if keyG is None:
                return np.array([np.sum(x) - 40, 
                             x[0] - 10, 
                             x[1] - 5, 
                             x[2] - 15, 
                             x[3] - 20, 
                             -x[0], 
                             -x[1], 
                             -x[2], 
                             -x[3]
                             ]).reshape(-1, 1)
            elif keyG == 'general':
                return np.array([np.sum(x) - 40, 
                             ]).reshape(-1, 1)
            elif keyG == 'box':
                return np.array([
                            [0,10], 
                            [0,5], 
                            [0,15], 
                            [0,20]])
            
        elif keyf == 'f':
            return np.sum((y - np.array([4, 13, 35, 2])) ** 2)
        elif keyf == 'g':
            A = np.array([[0.4, 0.7, 0, 0], [0.6, 0.3, 0, 0], [0, 0, 0.4, 0.7], [0, 0, 0.6, 0.3]])
            return np.concatenate([A @ y - x, 
                                   np.array([y[0] - 20]), np.array([y[1] - 20]), 
                                   np.array([y[2] - 40]), np.array([y[3] - 40]), 
                                   np.array([-y[0]]), np.array([-y[1]]), 
                                   np.array([-y[2]]), np.array([-y[3]])])

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.zeros(4)
            elif keyxy == 'y':
                a = np.array([1, 0, 1, 0])
                b = np.array([0, 1, 0, 1])
                return -(200 - 2 * a * y) * a - (160 - 2 * b * y) * b
            elif keyxy == 'xx':
                return np.zeros((4, 4))
            elif keyxy == 'xy':
                return np.zeros((4, 4))
            elif keyxy == 'yy':
                return -np.array([[-2, 0, -2, 0], [0, -2, 0, -2], [-2, 0, -2, 0], [0, -2, 0, -2]])
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[1, 1, 1, 1], np.eye(4), -np.eye(4)])
            elif keyxy == 'y':
                return np.zeros((9, 4))
            elif keyxy == 'xx':
                return np.zeros((36, 4))
            elif keyxy == 'xy':
                return np.zeros((36, 4))
            elif keyxy == 'yy':
                return np.zeros((36, 4))
        elif keyf == 'f':
            if keyxy == 'x':
                return np.zeros(4)
            elif keyxy == 'y':
                return 2 * (y - np.array([4, 13, 35, 2]))
            elif keyxy == 'xx':
                return np.zeros(4)
            elif keyxy == 'xy':
                return np.zeros(4)
            elif keyxy == 'yy':
                return 2 * np.eye(4)
        elif keyf == 'g':
            if keyxy == 'x':
                return np.concatenate([-np.eye(4), np.zeros((8, 4))])
            elif keyxy == 'y':
                A = np.array([[0.4, 0.7, 0, 0], [0.6, 0.3, 0, 0], [0, 0, 0.4, 0.7], [0, 0, 0.6, 0.3]])
                return np.concatenate([A, np.eye(4), -np.eye(4)])
            elif keyxy == 'xx':
                return np.zeros((48, 4))
            elif keyxy == 'xy':
                return np.zeros((48, 4))
            elif keyxy == 'yy':
                return np.zeros((48, 4))