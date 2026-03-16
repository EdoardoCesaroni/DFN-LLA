import numpy as np

def OutrataCervinka2009(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the OutrataCervinka2009 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [2, 2, 1, 3]
    """
    if keyf == 'dim':
        return np.array([2, 2, 1, 3])
    
    if keyxy is None:
        if keyf == 'F':
            return -np.dot([2, 0.5], x) - np.dot([0, 1], y)
        elif keyf == 'G':
            return np.array([[-np.inf,0], [-np.inf,np.inf]]) 
        elif keyf == 'f':
            return np.dot([1, -1], y) + np.dot(x, y) + 0.5 * np.dot(y, y)
        elif keyf == 'g':
            return np.dot(np.array([[0, 1], [-1, 1], [1, 1]]), y).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([-2, -0.5]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([0, -1]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 2))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([1, 0]).reshape(1, -1)
            elif keyxy == 'y':
                return np.zeros((1, 2))
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((2, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return y.reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([1, -1]).reshape(-1, 1) + x.reshape(-1, 1) + y.reshape(-1, 1)
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.eye(2)
            elif keyxy == 'yy':
                return np.eye(2)
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((3, 2))
            elif keyxy == 'y':
                return np.array([[0, 1], [-1, 1], [1, 1]])
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((6, 2))


