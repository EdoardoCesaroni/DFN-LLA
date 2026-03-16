import numpy as np

def NetworkDesignP2(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the NetworkDesignP2 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [5, 5, 5, 11]
    """
    if keyf == 'dim':
        return np.array([5, 5, 5, 11])
    
    if keyxy is None:
        if keyf == 'F':
            xy = y / (1 + x)
            return np.dot([50 + xy[0], 10 * xy[1], 10 + xy[2], 10 * xy[3], 50 + xy[4]], y) + np.sum(x)
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-1),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            xy = y / (1 + x) / 2
            return np.dot([50 + xy[0], 10 * xy[1], 10 + xy[2], 10 * xy[3], 50 + xy[4]], y)
        elif keyf == 'g':
            A = np.array([[1, 0, 1, 0, 1], [0, 1, -1, 0, -1], [-1, 0, -1, 1, 0]])
            return np.vstack([(np.dot(np.vstack([A, -A]), y) + np.array([-6, 0, 0, 6, 0, 0])).reshape(-1, 1), -y.reshape(-1, 1)])
    else:
        if keyf == 'F':
            a = np.array([2, 20, 2, 20, 2])
            if keyxy == 'x':
                return -(a / 2) * (y * y / (1 + x)**2) + np.ones(5)
            elif keyxy == 'y':
                return a * (y / (1 + x)) + np.array([50, 0, 10, 0, 50])
            elif keyxy == 'xx':
                return np.diag(a * (y * y / (1 + x)**3))
            elif keyxy == 'xy':
                return -np.diag(a * (y / (1 + x)**2))
            elif keyxy == 'yy':
                return np.diag(a / (1 + x))
        elif keyf == 'G':
            if keyxy == 'x':
                return -np.eye(5)
            elif keyxy == 'y':
                return np.zeros((5, 5))
            elif keyxy == 'xx':
                return np.zeros((25, 5))
            elif keyxy == 'xy':
                return np.zeros((25, 5))
            elif keyxy == 'yy':
                return np.zeros((25, 5))
        elif keyf == 'f':
            a = np.array([1, 10, 1, 10, 1])
            if keyxy == 'x':
                return -(a / 2) * (y * y / (1 + x)**2)
            elif keyxy == 'y':
                return a * (y / (1 + x)) + np.array([50, 0, 10, 0, 50])
            elif keyxy == 'xx':
                return np.diag(a * (y * y / (1 + x)**3))
            elif keyxy == 'xy':
                return -np.diag(a * (y / (1 + x)**2))
            elif keyxy == 'yy':
                return np.diag(a / (1 + x))
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((11, 5))
            elif keyxy == 'y':
                A = np.array([[1, 0, 1, 0, 1], [0, 1, -1, 0, -1], [-1, 0, -1, 1, 0]])
                return np.vstack([np.vstack([A, -A]), -np.eye(5)])
            elif keyxy == 'xx':
                return np.zeros((55, 5))
            elif keyxy == 'xy':
                return np.zeros((55, 5))
            elif keyxy == 'yy':
                return np.zeros((55, 5))


