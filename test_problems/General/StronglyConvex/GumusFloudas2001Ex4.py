import numpy as np

def GumusFloudas2001Ex4(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function defines the GumusFloudas2001Ex4 problem and its first and second order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 5, 2]
    """

    if keyf == 'dim':
        return 1, 1, 5, 2

    if keyxy is None:
        if keyf == 'F':
            return (x[0] - 3)**2 + (y[0] - 2)**2
        elif keyf == 'G':
            if keyG == None:
                return np.array([
                    [-x[0]],
                    [x[0] - 8],
                    [-2*x[0] + y[0] - 1],
                    [x[0] - 2*y[0] + 2],
                    [x[0] + 2*y[0] - 14]
                    ]).reshape(-1,1)
            
            elif keyG == 'general':
                return np.array([
                                [-2*x[0] + y[0] - 1],
                                [x[0] - 2*y[0] + 2],
                                [x[0] + 2*y[0] - 14]
                            ]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([
                    [0,8]])
            
        elif keyf == 'f':
            return (y[0] - 5)**2
        elif keyf == 'g':
            return np.array([
                [-y[0]],
                [y[0] - 10]
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x[0] - 3)
            elif keyxy == 'y':
                return 2 * (y[0] - 2)
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1, -2, 1, 1])
            elif keyxy == 'y':
                return np.array([0, 0, 1, -2, 2])
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros(5)

        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return 2 * (y[0] - 5)
            elif keyxy in ['xx', 'xy']:
                return 0
            elif keyxy == 'yy':
                return 2

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([-1, 1])
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros(2)


