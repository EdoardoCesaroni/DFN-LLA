import numpy as np

def TollSettingP2(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    # This function provides all functions defining the TollSettingP2 problem
    # and their first and second order derivatives.
    # [dim_x dim_y dim_G dim_g] = [3 18 3 38]

    if keyf == 'dim':
        return [3, 18, 3, 38]

    if keyxy is None:
        if keyf == 'F':
            return  -np.dot([y[0] + y[1], y[2] + y[3], y[4] + y[5]], x)
        elif keyf == 'G':
            return  np.hstack((np.zeros((len(x),1)),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return  np.dot([2 * x[0], 2 * x[0], 2 * x[1], 2 * x[1], 2 * x[2], 2 * x[2], 
                        5, 7, 14, 7, 2, 4, 29, 20, 12, 8, 5, 2], y)
        elif keyf == 'g':
            A = np.array([
                [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
                [1, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
                [0, 1, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0],
                [-1, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                [0, -1, 0, 1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0],
                [0, 0, -1, 0, -1, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                [0, 0, 0, -1, 0, -1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1]
            ])
            return np.concatenate([
                np.vstack([A, -A]) @ y + np.concatenate([-np.ones(4), np.zeros(6), np.ones(4), np.zeros(6)]),
                -y
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return  -np.array([[y[0] + y[1]], [y[2] + y[3]], [y[4] + y[5]]])
            elif keyxy == 'y':
                return  -np.array([[x[0]], [x[0]], [x[1]], [x[1]], [x[2]], [x[2]], *[0] * 12])
            elif keyxy == 'xx':
                return  np.array((3, 3))
            elif keyxy == 'xy':
                return  -np.array([
                    [1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 0, 1], [0, 0, 1], *[[0, 0, 0]] * 12
                ])
            elif keyxy == 'yy':
                return  np.array((18, 18))
        elif keyf == 'G':
            if keyxy == 'x':
                return  -np.eye(3, format='csr')
            elif keyxy == 'y':
                return  np.array((3, 18))
            elif keyxy == 'xx':
                return  np.array((9, 3))
            elif keyxy == 'xy':
                return  np.array((54, 3))
            elif keyxy == 'yy':
                return  np.array((54, 18))
        elif keyf == 'f':
            if keyxy == 'x':
                return  2 * np.array([[y[0] + y[1]], [y[2] + y[3]], [y[4] + y[5]]])
            elif keyxy == 'y':
                return  np.array([
                    [2 * x[0]], [2 * x[0]], [2 * x[1]], [2 * x[1]], [2 * x[2]], [2 * x[2]],
                    [5], [7], [14], [7], [2], [4], [29], [20], [12], [8], [5], [2]
                ])
            elif keyxy == 'xx':
                return  np.array((3, 3))
            elif keyxy == 'xy':
                return  np.array([
                    [2, 0, 0], [2, 0, 0], [0, 2, 0], [0, 2, 0], [0, 0, 2], [0, 0, 2], *[[0, 0, 0]] * 12
                ])
            elif keyxy == 'yy':
                return  np.array((18, 18))
            elif keyxy in ['yxx', 'yxy', 'yyy']:
                return  np.array([])
        elif keyf == 'g':
            if keyxy == 'x':
                return  np.array((38, 3))
            elif keyxy == 'y':
                A = np.array([
                    [0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1],
                    [1, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
                    [0, 1, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0],
                    [-1, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
                    [0, -1, 0, 1, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0],
                    [0, 0, -1, 0, -1, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1, 0, 0, 0],
                    [0, 0, 0, -1, 0, -1, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 1]
                ])
                return  np.array(np.vstack([A, -A, -np.eye(18, format='csr')]))
            elif keyxy == 'xx':
                return  np.array((114, 3))
            elif keyxy == 'xy':
                return  np.array((684, 3))
            elif keyxy == 'yy':
                return  np.array((684, 18))
            elif keyxy in ['yxx', 'yxy', 'yyy']:
                return  np.array([])



