import numpy as np

def MuuQuy2003Ex2(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the MuuQuy2003Ex2 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [2, 3, 3, 4]
    """

    if keyf == 'dim':
        return [2, 3, 3, 4]

    if keyxy is None:
        if keyf == 'F':
            return np.dot([-7, 4], x) + y[0]**2 + y[2]**2 - y[0] * y[2] - 4 * y[1]
        elif keyf == 'G':
            if keyG == None:
                return np.vstack((-x.reshape(2, 1), np.sum(x) - 1))
            
            elif keyG == 'general':
                return np.array(np.sum(x) - 1)

            elif keyG == 'box':
                return np.array([[0,np.inf],[0,np.inf]])
            
        elif keyf == 'f':
            return (y[0]**2 + y[1]**2 / 2 + y[2]**2 / 2 +
                    y[0] * y[1] + (1 - 3 * x[0]) * y[0] + (1 + x[1]) * y[1])
        elif keyf == 'g':
            return np.vstack((np.dot([2, 1, -1], y) + np.dot([1, -2], x) + 2, -y.reshape(3, 1)))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([-7, 4]).reshape(2, 1)
            elif keyxy == 'y':
                return np.array([2 * y[0] - y[2], -4, 2 * y[2] - y[0]]).reshape(3, 1)
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((3, 2))
            elif keyxy == 'yy':
                return np.array([[2, 0, -1], [0, 0, 0], [-1, 0, 2]])
        elif keyf == 'G':
            if keyxy == 'x':
                return np.vstack((-np.eye(2), np.ones((1, 2))))
            elif keyxy == 'y':
                return np.zeros((3, 3))
            elif keyxy == 'xx':
                return np.zeros((6, 2))
            elif keyxy == 'xy':
                return np.zeros((9, 2))
            elif keyxy == 'yy':
                return np.zeros((9, 3))
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([-3 * y[0], y[1]]).reshape(2, 1)
            elif keyxy == 'y':
                return np.array([
                    2 * y[0] + y[1] + 1 - 3 * x[0],
                    y[1] + y[0] + 1 + x[1],
                    y[2]
                ]).reshape(3, 1)
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.array([[-3, 0], [0, 1], [0, 0]])
            elif keyxy == 'yy':
                return np.array([[2, 1, 0], [1, 1, 0], [0, 0, 1]])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.vstack((np.array([[1, -2]]), np.zeros((3, 2))))
            elif keyxy == 'y':
                return np.vstack((np.array([[2, 1, -1]]), -np.eye(3)))
            elif keyxy == 'xx':
                return np.zeros((8, 2))
            elif keyxy == 'xy':
                return np.zeros((12, 2))
            elif keyxy == 'yy':
                return np.zeros((12, 3))


