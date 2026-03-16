import numpy as np

def LuDebSinha2016e(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    # This file provides all functions defining LuDebSinha2016e problem 
    # and their first and second order derivatives.
    # [dim_x dim_y dim_G dim_g] = [1 2 6 3]

    if keyf == 'dim':
        return [1, 2, 6, 3]

    if keyxy is None:
        if keyf == 'F':
            return (x - 2.5)**2 / 0.04 + (y[1] - 50)**2 / 900
        elif keyf == 'G':
            if keyG is None:
                return np.array([2 - x, 
                                x - 3, 
                                -4 - y[0],
                            -10 + y[0], 
                            -y[1] - 100,
                            y[1] - 200
                            ]).reshape(-1,1)
            elif keyG == 'general':
                return np.array([-4 - y[0],
                             -10 + y[0], 
                             -y[1] - 100,
                             y[1] - 200
                             ]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([[2,3]])
            
            return 
        elif keyf == 'f':
            return -y[1]
        elif keyf == 'g':
            return np.array([
                -x * (y[0] - 2)**2 + y[1],
                12.5 * x * (y[0] - 5) - y[1],
                -5 * (y[0] + 4 - x) * (y[0] + 8 - x) + y[1]
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return (x - 2.5) / 0.02
            elif keyxy == 'y':
                return np.array([0, (y[1] - 50) / 450])
            elif keyxy == 'xx':
                return 50
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return np.array([[0, 0], [0, 1 / 450]])
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1, np.zeros(4)])
            elif keyxy == 'y':
                return np.array([np.zeros((2, 2)), -np.eye(2), np.eye(2)])
            elif keyxy == 'xx':
                return np.zeros(6)
            elif keyxy == 'xy':
                return np.zeros(12)
            elif keyxy == 'yy':
                return np.zeros((12, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return np.array([0, -1])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([
                    -(y[0] - 2)**2, 12.5 * (y[0] - 5), 10 * y[0] + 60 - 10 * x
                ])
            elif keyxy == 'y':
                return np.array([
                    -2 * x * (y[0] - 2), 1, 12.5 * x, -1, -10 * y[0] - 60 + 10 * x, 1
                ])
            elif keyxy == 'xx':
                return np.array([0, 0, -10])
            elif keyxy == 'xy':
                return np.array([2 * (2 - y[0]), 0, 12.5, 0, 10, 0])
            elif keyxy == 'yy':
                return np.concatenate([
                    -2 * x, 0, 0, 0, np.zeros((2, 2)), -10, 0, 0, 0
                ])
    


