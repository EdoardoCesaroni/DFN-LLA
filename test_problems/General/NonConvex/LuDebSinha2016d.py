import numpy as np

def LuDebSinha2016d(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    # This file provides all functions defining LuDebSinha2016d problem 
    # and their first and second order derivatives.
    # [dim_x dim_y dim_G dim_g] = [2 2 11 3]

    # NOTE: This problem is defined differently in the reference PDF;
    # the formulation below matches the MATLAB implementation.


    if keyf == 'dim':
        return np.array([2, 2, 11, 3])
    
    if keyxy is None:
        if keyf == 'F':
            return -x[1]
        elif keyf == 'G':
            y1 = y[0] / 14 + 16 / 7

            if keyG is None:
                return np.array([
                -4 - x[0],
                -100 - x[1],
                x[0] - 10,
                x[1] - 200,
                -4 - y[0],
                - 10 + y[0],
                - y[1] - 100,
                y[1] - 200,
                -y1 * (x[0] - 2)**2 + x[1],
                12.5 * y1 * (x[0] - 5) - x[1],
                -5 * (x[0] + 4 - y1) * (x[0] + 8 - y1) + x[1]
                    ]).reshape(-1,1)
            elif keyG == 'general':
                return np.array([
                -4 - y[0],
                -10 + y[0],
                - y[1] - 100,
                y[1] - 200,
                -y1 * (x[0] - 2)**2 + x[1],
                12.5 * y1 * (x[0] - 5) - x[1],
                -5 * (x[0] + 4 - y1) * (x[0] + 8 - y1) + x[1]
                    ]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([
                [-4,10],
                [-100,200]
                    ])
        elif keyf == 'f':
            return -y[1]
        elif keyf == 'g':
            x1 = x[0] / 14 + 16 / 7
            return np.array([
                -x1 * (y[0] - 2)**2 + y[1],
                12.5 * x1 * (y[0] - 5) - y[1],
                -5 * (y[0] + 4 - x1) * (y[0] + 8 - x1) + y[1]
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([0, -1])
            elif keyxy == 'y':
                return np.array([0, 0])
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros(2)
        elif keyf == 'G':
            y1 = y[0] / 14 + 16 / 7
            if keyxy == 'x':
                return np.array([
                    -np.eye(2), np.eye(2), np.zeros((4, 2)),
                    -2 * y1 * (x[0] - 2), 1, 12.5 * y1, -1, 
                    -10 * x[0] - 60 + 10 * y1, 1
                ])
            elif keyxy == 'y':
                return np.array([
                    np.zeros((4, 2)), -np.eye(2), np.eye(2),
                    -(x[0] - 2)**2 / 14, 0, 12.5 * (x[0] - 5) / 14, 0,
                    (10 * x[0] + 60 - 10 * y1) / 14, 0
                ])
            elif keyxy == 'xx':
                return np.array([
                    np.zeros((16, 2)), -2 * y1, 0, 0, 0, np.zeros((2, 2)),
                    -10, 0, 0, 0
                ])
            elif keyxy == 'xy':
                return np.array([
                    np.zeros((16, 2)), (2 - x[0]) / 7, 0, 0, 0, 
                    12.5 / 14, 0, 0, 0, 10 / 14, 0, 0, 0
                ])
            elif keyxy == 'yy':
                return np.array([
                    np.zeros((20, 2)), -5 / 98, 0, 0, 0
                ])
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([0, -1])
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros(2)
        elif keyf == 'g':
            x1 = x[0] / 14 + 16 / 7
            if keyxy == 'x':
                return np.array([
                    -(y[0] - 2)**2 / 14, 0,
                    12.5 * (y[0] - 5) / 14, 0,
                    (10 * y[0] + 60 - 10 * x1) / 14, 0
                ])
            elif keyxy == 'y':
                return np.array([
                    -2 * x1 * (y[0] - 2), 1,
                    12.5 * x1, -1,
                    -10 * y[0] - 60 + 10 * x1, 1
                ])
            elif keyxy == 'xx':
                return np.array([
                    np.zeros((4, 2)), -5 / 98, 0, 0
                ])
            elif keyxy == 'xy':
                return np.array([
                    (2 - y[0]) / 7, 0, 0, 0,
                    12.5 / 14, 0, 0, 0,
                    10 / 14, 0, 0, 0
                ])
            elif keyxy == 'yy':
                return np.concatenate([
                    -2 * x1, 0, 0, 0,
                    np.zeros((2, 2)), -10, 0, 0, 0
                ])

