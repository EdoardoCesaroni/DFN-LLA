import numpy as np

def KleniatiAdjiman2014Ex4(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function defines the KleniatiAdjiman2014Ex4 bilevel problem.

    Input:
        x     : np.array, shape (5,)
        y     : np.array, shape (5,)
        keyf  : str, one of 'F', 'G', 'f', 'g'
        keyxy : str or None, one of None, 'x', 'y', 'xx', 'xy', 'yy'

    Output:
        w : scalar or np.array depending on the request
    """
    # Problem dimensions: [dim_x dim_y dim_G dim_g] = [5 5 13 11]
    if keyf == 'dim':
        return 5, 5, 13, 11

    if keyxy is None:
        if keyf == 'F':
            return -np.sum(x**2 + y**2)
        elif keyf == 'G':
            if keyG == None:
                G = np.zeros((13, 1))
                G[0:5, 0] = -x - 1
                G[5:10, 0] = x - 1
                G[10] = y[0] * y[1] - x[0]
                G[11] = x[0] - np.exp(x[1]) + y[2]
                G[12] = x[1] * y[0]**2
                return G
            elif keyG == 'general':
                G = np.zeros((3, 1))
                G[0] = y[0] * y[1] - x[0]
                G[1] = x[0] - np.exp(x[1]) + y[2]
                G[2] = x[1] * y[0]**2
                return G
            elif keyG == 'box':
                return np.hstack((np.ones((len(x),1))*(-1),np.ones((len(x),1))))

        elif keyf == 'f':
            return y[0]**3 + (x[0] + x[1]) * y[1]**2 + 0.1 * y[2] + (y[3]**2 + y[4]**2) * x[2] * x[3] * x[4]
        elif keyf == 'g':
            # g = np.zeros((11, 1))
            # g[0:5, 0] = -y - 1
            # g[5:10, 0] = y - 1
            # g[10] = x[0] - 0.2 - y[2]**2
            g = np.vstack(((-y - 1).reshape(-1, 1), (y - 1).reshape(-1, 1), x[0] - 0.2 - y[2]**2))
            return g
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -2 * x
            elif keyxy == 'y':
                return -2 * y
            elif keyxy == 'xx':
                return -2 * np.eye(5)
            elif keyxy == 'xy':
                return np.zeros((5, 5))
            elif keyxy == 'yy':
                return -2 * np.eye(5)

        elif keyf == 'G':
            if keyxy == 'x':
                w = np.zeros((13, 5))
                w[0:5, :] = -np.eye(5)
                w[5:10, :] = np.eye(5)
                w[10, 0] = -1
                w[11, 0] = 1
                w[11, 1] = -np.exp(x[1])
                w[12, 1] = y[0]**2
            elif keyxy == 'y':
                w = np.zeros((13, 5))
                w[10, 0] = y[1]
                w[10, 1] = y[0]
                w[11, 2] = 1
                w[12, 0] = 2 * x[1] * y[0]
            elif keyxy == 'xx':
                w = np.zeros((13*5, 5))
                w[56, 1] = -np.exp(x[1])  # entry (11,2)
            elif keyxy == 'xy':
                w = np.zeros((13*5, 5))
                w[60, 1] = 2 * y[0]       # entry (13,2)
            elif keyxy == 'yy':
                w = np.zeros((13*5, 5))
                w[50, 1] = 1              # (11,2)
                w[51, 0] = 1              # (11,1)
                w[60, 0] = 2 * x[1]       # (13,1)

        elif keyf == 'f':
            y45 = y[3]**2 + y[4]**2
            x34 = x[2] * x[3]
            x35 = x[2] * x[4]
            x45 = x[4] * x[3]
            x345 = x34 * x[4]

            if keyxy == 'x':
                w = np.array([
                    y[1]**2,
                    y[1]**2,
                    y45 * x45,
                    y45 * x35,
                    y45 * x34
                ])
            elif keyxy == 'y':
                w = np.array([
                    3 * y[0]**2,
                    2 * (x[0] + x[1]) * y[1],
                    0.1,
                    2 * y[3] * x345,
                    2 * y[4] * x345
                ])
            elif keyxy == 'xx':
                w = y45 * np.array([
                    [0, 0, 0, x[4], x[3]],
                    [0, 0, x[4], 0, x[2]],
                    [0, 0, x[3], x[2], 0],
                    [0, 0, 0, 0, 0],
                    [0, 0, 0, 0, 0]
                ])
            elif keyxy == 'xy':
                w = np.zeros((5, 5))
                w[0, 0] = 0
                w[1, 0] = 2 * y[1]
                w[1, 1] = 2 * y[1]
                w[3, 2] = 2 * y[3] * x45
                w[3, 3] = 2 * y[3] * x35
                w[3, 4] = 2 * y[3] * x34
                w[4, 2] = 2 * y[4] * x45
                w[4, 3] = 2 * y[4] * x35
                w[4, 4] = 2 * y[4] * x34
            elif keyxy == 'yy':
                w = np.diag([
                    6 * y[0],
                    2 * (x[0] + x[1]),
                    0,
                    2 * x345,
                    2 * x345
                ])

        elif keyf == 'g':
            if keyxy == 'x':
                w = np.zeros((11, 5))
                w[10, 0] = 1
            elif keyxy == 'y':
                w = np.zeros((11, 5))
                w[0:5, :] = -np.eye(5)
                w[5:10, :] = np.eye(5)
                w[10, 2] = -2 * y[2]
            elif keyxy == 'xx':
                w = np.zeros((11*5, 5))
            elif keyxy == 'xy':
                w = np.zeros((11*5, 5))
            elif keyxy == 'yy':
                w = np.zeros((11*5, 5))
                w[52, 2] = -2  # (11,3)

    return w
