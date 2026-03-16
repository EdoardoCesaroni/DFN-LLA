import numpy as np

def TollSettingP3(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the TollSettingP3 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [3, 18, 3, 38]
    """
    if keyf == 'dim':
        return np.array([3, 18, 3, 38])
        
    if keyxy is None:
        if keyf == 'F':
            return -np.dot([y[0] + 10 * y[1], y[2] + 10 * y[3], y[4] + 10 * y[5]], x)
        elif keyf == 'G':
            return np.hstack((np.zeros((len(x),1)),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return np.dot(
                np.array([2 * x[0], 20 * x[0], 2 * x[1], 20 * x[1], 2 * x[2], 20 * x[2], 5, 7, 14, 7, 2, 4, 29, 20, 12, 8, 5, 2], dtype=np.double), y
            )
        elif keyf == 'g':
            A = np.array([
                [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
                [1, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
                [0, 10, 0, 0, 0, 10, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0],
                [-1, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                [0, -10, 0, 10, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, -1, 0, -1, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, -10, 0, -10, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1]
            ], dtype=np.double)
            return np.vstack([(np.dot(np.vstack([A, -A]), y) + np.concatenate([-np.ones(4), np.zeros(6), np.ones(4), np.zeros(6)])).reshape(-1,1), -y.reshape(-1,1)])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -np.array([y[0] + 10 * y[1], y[2] + 10 * y[3], y[4] + 10 * y[5]])
            elif keyxy == 'y':
                return -np.array([x[0], 10 * x[0], x[1], 10 * x[1], x[2], 10 * x[2]] + [0] * 12)
            elif keyxy == 'xx':
                return np.zeros((3, 3))
            elif keyxy == 'xy':
                return -np.array([[1, 0, 0], [10, 0, 0], [0, 1, 0], [0, 10, 0], [0, 0, 1], [0, 0, 10]] + [[0, 0, 0]] * 12)
            elif keyxy == 'yy':
                return np.zeros((18, 18))
        elif keyf == 'G':
            if keyxy == 'x':
                return -np.eye(3)
            elif keyxy == 'y':
                return np.zeros((3, 18))
            elif keyxy == 'xx':
                return np.zeros((9, 3))
            elif keyxy == 'xy':
                return np.zeros((54, 3))
            elif keyxy == 'yy':
                return np.zeros((54, 18))
        elif keyf == 'f':
            if keyxy == 'x':
                return 2 * np.array([y[0] + 10 * y[1], y[2] + 10 * y[3], y[4] + 10 * y[5]])
            elif keyxy == 'y':
                return np.array([2 * x[0], 20 * x[0], 2 * x[1], 20 * x[1], 2 * x[2], 20 * x[2], 5, 7, 14, 7, 2, 4, 29, 20, 12, 8, 5, 2])
            elif keyxy == 'xx':
                return np.zeros((3, 3))
            elif keyxy == 'xy':
                return np.array([[2, 0, 0], [20, 0, 0], [0, 2, 0], [0, 20, 0], [0, 0, 2], [0, 0, 20]] + [[0, 0, 0]] * 12)
            elif keyxy == 'yy':
                return np.zeros((18, 18))
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((38, 3))
            elif keyxy == 'y':
                A = np.array([
                    [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
                    [1, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
                    [0, 10, 0, 0, 0, 10, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0],
                    [-1, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                    [0, -10, 0, 10, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0],
                    [0, 0, -1, 0, -1, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                    [0, 0, 0, -10, 0, -10, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1]
                ])
                return np.vstack([A, -A, -np.eye(18)])
            elif keyxy == 'xx':
                return np.zeros((114, 3))
            elif keyxy == 'xy':
                return np.zeros((684, 3))
            elif keyxy == 'yy':
                return np.zeros((684, 18))
 


