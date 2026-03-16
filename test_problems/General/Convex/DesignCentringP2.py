import numpy as np

def DesignCentringP2(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the DesignCentringP2 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [4, 6, 5, 3]
    """
    if keyf == 'dim':
        return np.array([4, 6, 5, 3])
    
    if keyxy is None:
        if keyf == 'F':
            return -np.pi * x[2] * x[3]
        elif keyf == 'G':
            if keyG is None:
                return np.array([
                        -y[0] - y[1]**2,
                        y[2] / 4 + y[3] - 3 / 4,
                        -y[5] - 1,
                        x[2] - 1,
                        x[3] - 1
                    ]).reshape(-1, 1)
            elif keyG == 'general':
                return np.array([
                -y[0] - y[1]**2,
                y[2] / 4 + y[3] - 3 / 4,
                -y[5] - 1,
                    ]).reshape(-1, 1)
            elif keyG == 'box':
                return np.array([
                    [-np.inf,np.inf],
                    [-np.inf,np.inf],
                    [-np.inf, 1],
                    [-np.inf, 1]
                    ])

        elif keyf == 'f':
            return y[0] + y[1]**2 - y[2] / 4 - y[3] + y[5]
        elif keyf == 'g':
            # print(y)
            # print(x)
            # print('primo')
            # print((x[0] - y[0])**2 / x[2]**2 + (x[1] - y[1])**2 / x[3]**2)
            # print('secondo')
            # print((x[0] - y[2])**2 / x[2]**2 + (x[1] - y[3])**2 / x[3]**2)
            # print('terzo')
            # print((x[0] - y[4])**2 / x[2]**2 + (x[1] - y[5])**2 / x[3]**2)
            return np.array([
                (x[0] - y[0])**2 / x[2]**2 + (x[1] - y[1])**2 / x[3]**2 - 1,
                (x[0] - y[2])**2 / x[2]**2 + (x[1] - y[3])**2 / x[3]**2 - 1,
                (x[0] - y[4])**2 / x[2]**2 + (x[1] - y[5])**2 / x[3]**2 - 1
            ]).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([0, 0, -np.pi * x[3], -np.pi * x[2]])
            elif keyxy == 'y':
                return np.zeros(6)
            elif keyxy == 'xx':
                w = np.zeros((4, 4))
                w[2, 3] = w[3, 2] = -np.pi
                return w
            elif keyxy == 'xy':
                return np.zeros((6, 4))
            elif keyxy == 'yy':
                return np.zeros((6, 6))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.vstack([np.zeros((3, 4)), [0, 0, 1, 0], [0, 0, 0, 1]])
            elif keyxy == 'y':
                return np.array([
                    [-1, -2 * y[1], 0, 0, 0, 0],
                    [0, 0, 1 / 4, 1, 0, 0],
                    [0, 0, 0, 0, 0, -1],
                    [0, 0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0]
                ])
            elif keyxy == 'xx':
                return np.zeros((20, 4))
            elif keyxy == 'xy':
                return np.zeros((30, 4))
            elif keyxy == 'yy':
                w = np.zeros((30, 6))
                w[1, 1] = -2
                return w
        elif keyf == 'f':
            if keyxy == 'x':
                return np.zeros(4)
            elif keyxy == 'y':
                return np.array([1, 2 * y[1], -1 / 4, -1, 0, 1])
            elif keyxy == 'xx':
                return np.zeros((4, 4))
            elif keyxy == 'xy':
                return np.zeros((6, 4))
            elif keyxy == 'yy':
                w = np.zeros((6, 6))
                w[1, 1] = 2
                return w
        elif keyf == 'g':
            xy = [
                (x[0] - y[0], x[1] - y[1]),
                (x[0] - y[2], x[1] - y[3]),
                (x[0] - y[4], x[1] - y[5])
            ]
            if keyxy == 'x':
                return 2 * np.array([
                    [xy[0][0] / x[2]**2, xy[0][1] / x[3]**2, -xy[0][0]**2 / x[2]**3, -xy[0][1]**2 / x[3]**3],
                    [xy[1][0] / x[2]**2, xy[1][1] / x[3]**2, -xy[1][0]**2 / x[2]**3, -xy[1][1]**2 / x[3]**3],
                    [xy[2][0] / x[2]**2, xy[2][1] / x[3]**2, -xy[2][0]**2 / x[2]**3, -xy[2][1]**2 / x[3]**3]
                ])
            elif keyxy == 'y':
                return 2 * np.array([
                    [-xy[0][0] / x[2]**2, -xy[0][1] / x[3]**2, 0, 0, 0, 0],
                    [0, 0, -xy[1][0] / x[2]**2, -xy[1][1] / x[3]**2, 0, 0],
                    [0, 0, 0, 0, -xy[2][0] / x[2]**2, -xy[2][1] / x[3]**2]
                ])
            elif keyxy == 'xx':
                w = []
                for i in range(3):
                    w.append([
                        [1 / x[2]**2, 0, -2 * xy[i][0] / x[2]**3, 0],
                        [0, 1 / x[3]**2, 0, -2 * xy[i][1] / x[3]**3],
                        [-2 * xy[i][0] / x[2]**3, 0, 3 * xy[i][0]**2 / x[2]**4, 0],
                        [0, -2 * xy[i][1] / x[3]**3, 0, 3 * xy[i][1]**2 / x[3]**4]
                    ])
                return 2 * np.vstack(w)
            elif keyxy == 'xy':
                w = []
                for i in range(3):
                    w.append([
                        [-1 / x[2]**2, 0, 2 * xy[i][0] / x[2]**3, 0],
                        [0, -1 / x[3]**2, 0, 2 * xy[i][1] / x[3]**3]
                    ])
                return 2 * np.vstack(w + [np.zeros((6, 4))] * 2)
            elif keyxy == 'yy':
                w = np.zeros((18, 6))
                w[0, 0] = 2 / x[2]**2
                w[1, 1] = 2 / x[3]**2
                w[8, 2] = 2 / x[2]**2
                w[9, 3] = 2 / x[3]**2
                w[16, 4] = 2 / x[2]**2
                w[17, 5] = 2 / x[3]**2
                return w



