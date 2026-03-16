import numpy as np

def MuuQuy2003Ex1(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the MuuQuy2003Ex1 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 2, 2, 3]
    """
    if keyf == 'dim':
        return [1, 2, 2, 3]

    if keyxy is None:
        if keyf == 'F':
            return x[0]**2 - 4 * x[0] + np.dot(y, y)
        elif keyf == 'G':
            return np.array([[0,2]]) 
        elif keyf == 'f':
            return y[0]**2 + y[1]**2 / 2 + y[0] * y[1] + np.dot(np.array([1 - 3 * x[0], 1 + x[0]]), y)
        elif keyf == 'g':
            return np.vstack(([2, 1] @ y - 2 * x[0] - 1, -y.reshape(-1,1)))
        
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x[0] - 4
            elif keyxy == 'y':
                return 2 * y
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return 2 * np.eye(2)
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1]).reshape(2, 1)
            elif keyxy == 'y':
                return np.zeros((2, 2))
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((4, 1))
            elif keyxy == 'yy':
                return np.zeros((4, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return -3 * y[0] + y[1]
            elif keyxy == 'y':
                return np.array([2 * y[0] + y[1] + 1 - 3 * x[0], y[1] + y[0] + 1 + x]).reshape(2, 1)
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([-3, 1]).reshape(2, 1)
            elif keyxy == 'yy':
                return np.array([[2, 1], [1, 1]])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([-2, 0, 0]).reshape(3, 1)
            elif keyxy == 'y':
                return np.vstack((np.array([2, 1]), -np.eye(2)))
            elif keyxy == 'xx':
                return np.zeros((3, 1))
            elif keyxy == 'xy':
                return np.zeros((6, 1))
            elif keyxy == 'yy':
                return np.zeros((6, 2))
 

