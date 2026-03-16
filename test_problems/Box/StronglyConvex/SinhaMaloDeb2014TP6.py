import numpy as np

def SinhaMaloDeb2014TP6(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the SinhaMaloDeb2014TP6 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 2, 1, 6]
    """
    if keyf == 'dim':
        return np.array([1, 2, 1, 6])
    
    if keyxy is None:
        if keyf == 'F':
            return (x[0] - 1)**2 - 2 * x[0] + 2 * y[0]
        elif keyf == 'G':
            return np.array([[0,np.inf]])
        elif keyf == 'f':
            return np.sum((2 * y - np.array([4, 1]))**2) + x[0] * y[0]
        elif keyf == 'g':
            return np.vstack((
                -y.reshape(-1, 1),
                4 * x[0] + np.array([5, 4]) @ y - 12,
                -4 * x[0] + np.array([-5, 4]) @ y + 4,
                4 * x[0] + np.array([-4, 5]) @ y - 4,
                -4 * x[0] + np.array([4, 5]) @ y - 4
            ))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x - 1) - 2
            elif keyxy == 'y':
                return np.array([2, 0])
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'G':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.zeros((1, 2))
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return y[0]
            elif keyxy == 'y':
                return 4 * (2 * y - np.array([4, 1])) + np.array([x, 0])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([1, 0])
            elif keyxy == 'yy':
                return 8 * np.eye(2)
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0, 4, -4, 4, -4]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.vstack((
                    -np.eye(2),
                    np.array([[5, 4], [-5, 4], [-4, 5], [4, 5]])
                ))
            elif keyxy == 'xx':
                return np.zeros((6, 1))
            elif keyxy == 'xy':
                return np.zeros((12, 1))
            elif keyxy == 'yy':
                return np.zeros((12, 2))


