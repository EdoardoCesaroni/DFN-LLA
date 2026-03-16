import numpy as np

def MitsosBarton2006Ex325(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function defines the MitsosBarton2006Ex325 problem and its derivatives.
    [dim_x dim_y dim_G dim_g] = [2, 3, 6, 9]
    """
    
    if keyf == 'dim':
        return 2, 3, 6, 9

    if keyxy is None:
        if keyf == 'F':
            return x[0]*y[0] + x[1]*y[0]**2 - x[0]*x[1]*y[2]
        elif keyf == 'G':
            if keyG == None:
                return np.array([
                            -x[0] - 1,
                            -x[1] - 1,
                            x[0] - 1,
                            x[1] - 1,
                            0.1*y[0]*y[1] - x[0]**2,
                            x[1]*y[0]**2
                        ]).reshape(-1,1)
            elif keyG == 'general':
                    return np.array([
                            0.1*y[0]*y[1] - x[0]**2,
                            x[1]*y[0]**2
                        ]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([[-1,1],[-1,1]])
        elif keyf == 'f':
            return x[0]*y[0]**2 + x[1]*y[1]*y[2]
        elif keyf == 'g':
            return np.array([
                -y[0] - 1,
                -y[1] - 1,
                -y[2] - 1,
                y[0] - 1,
                y[1] - 1,
                y[2] - 1,
                y[0]**2 - y[1]*y[2],
                y[1]**2 * y[2] - y[0]*x[0],
                -y[2]**2 + 0.1
            ])
    
    elif keyf == 'F':
        if keyxy == 'x':
            return np.array([y[0] - x[1]*y[2], y[0]**2 - x[0]*y[2]])
        elif keyxy == 'y':
            return np.array([x[0] + 2*x[1]*y[0], 0.0, -x[0]*x[1]])
        elif keyxy == 'xx':
            return np.array([[0.0, -y[2]], [-y[2], 0.0]])
        elif keyxy == 'xy':
            return np.array([[1.0, 2*y[0]], [0.0, 0.0], [-x[1], -x[0]]])
        elif keyxy == 'yy':
            return np.array([[2*x[1], 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    elif keyf == 'G':
        if keyxy == 'x':
            return np.vstack([
                -np.eye(2),
                np.eye(2),
                np.array([[-2*x[0], 0.0]]),
                np.array([[0.0, y[0]**2]])
            ])
        elif keyxy == 'y':
            return np.vstack([
                np.zeros((4, 3)),
                np.array([[0.1*y[1], 0.1*y[0], 0.0]]),
                np.array([[2*x[1]*y[0], 0.0, 0.0]])
            ])
        elif keyxy == 'xx':
            w = np.zeros((12, 2))
            w[8, 0] = -2
            return w
        elif keyxy == 'xy':
            w = np.zeros((18, 2))
            w[15, 1] = 2*y[0]
            return w
        elif keyxy == 'yy':
            w = np.zeros((18, 3))
            w[12, 1] = 0.1
            w[13, 0] = 0.1
            w[15, 0] = 2*x[1]
            return w

    elif keyf == 'f':
        if keyxy == 'x':
            return np.array([y[0]**2, y[1]*y[2]])
        elif keyxy == 'y':
            return np.array([2*x[0]*y[0], x[1]*y[2], x[1]*y[1]])
        elif keyxy == 'xx':
            return np.zeros((2, 2))
        elif keyxy == 'xy':
            return np.array([
                [2*y[0], 0.0],
                [0.0, y[2]],
                [0.0, y[1]]
            ])
        elif keyxy == 'yy':
            return np.array([
                [2*x[0], 0.0, 0.0],
                [0.0, 0.0, x[1]],
                [0.0, x[1], 0.0]
            ])

    elif keyf == 'g':
        if keyxy == 'x':
            w = np.zeros((9, 2))
            w[7, 0] = -y[0]
            return w
        elif keyxy == 'y':
            return np.vstack([
                -np.eye(3),
                np.eye(3),
                np.array([[2*y[0], -y[2], -y[1]]]),
                np.array([[-x[0], 2*y[1]*y[2], y[1]**2]]),
                np.array([[0.0, 0.0, -2*y[2]]])
            ])
        elif keyxy == 'xx':
            return np.zeros((18, 2))
        elif keyxy == 'xy':
            w = np.zeros((27, 2))
            w[20, 0] = -1
            return w
        elif keyxy == 'yy':
            w = np.zeros((27, 3))
            w[18, 0] = 2.0
            w[19, 2] = -1.0
            w[20, 1] = -1.0
            w[23, 1] = 2*y[2]
            w[23, 2] = 2*y[1]
            w[24, 1] = 2*y[2]
            w[25, 2] = -2
            return w
