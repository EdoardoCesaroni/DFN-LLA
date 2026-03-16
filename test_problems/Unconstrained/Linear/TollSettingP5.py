import numpy as np

def TollSettingP5(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the TollSettingP5 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 4, 0, 8]
    """

    if keyf == 'dim':
        return np.array([1, 4, 0, 8])
    
    if keyxy is None:
        if keyf == 'F':
            return -(y[1] + y[2]) * x
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # Empty array
        elif keyf == 'f':
            return np.dot([8, 3 + 2 * x[0], 4 + 2 * x[0], 6], y)
        elif keyf == 'g':
            A = np.array([
                [1, 1, 0, 0],
                [0, 0, 1, 1]
            ], dtype = np.double)
            return np.vstack([
                (np.dot(np.vstack([A, -A]), y) + np.array([-1, -1, 1, 1])).reshape(-1, 1),
                -y.reshape(-1, 1)
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -(y[1] + y[2])
            elif keyxy == 'y':
                return -np.array([[0], [x], [x], [0]])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return -np.array([[0], [1], [1], [0]])
            elif keyxy == 'yy':
                return np.zeros((4, 4))
        elif keyf == 'G':
            return np.array([])  # Empty array for all cases
        elif keyf == 'f':
            if keyxy == 'x':
                return 2 * (y[1] + y[2])
            elif keyxy == 'y':
                return np.array([[8], [3 + 2 * x], [4 + 2 * x], [6]])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([[0], [2], [2], [0]])
            elif keyxy == 'yy':
                return np.zeros((4, 4))
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((8, 1))
            elif keyxy == 'y':
                A = np.array([
                    [1, 1, 0, 0],
                    [0, 0, 1, 1]
                ])
                return np.vstack([A, -A, -np.eye(4)])
            elif keyxy == 'xx':
                return np.zeros((8, 1))
            elif keyxy == 'xy':
                return np.zeros((32, 1))
            elif keyxy == 'yy':
                return np.zeros((32, 4))
   


