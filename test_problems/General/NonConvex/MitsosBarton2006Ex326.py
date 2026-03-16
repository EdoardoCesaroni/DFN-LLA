import numpy as np

def MitsosBarton2006Ex326(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This file provides all functions defining MitsosBarton2006Ex326 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 3 7 6]
    """
    if keyf == 'dim':
        return np.array([2, 3, 7, 6])

    if keyxy is None:
        if keyf == 'F':
            return x[0]*y[0] + x[1]*y[1]**2 + x[0]*x[1]*y[2]**3
        elif keyf == 'G':
            if keyG == None:
                G = [
                    -x[0] - 1,
                    -x[1] - 1,
                    x[0] - 1,
                    x[1] - 1,
                    0.1 - x[0]**2,
                    1.5 - np.sum(y**2),
                    -2.5 + np.sum(y**2)
                ]
                return np.array(G).reshape(-1, 1)  
            elif keyG == 'general':
                G = [
                    0.1 - x[0]**2,
                    1.5 - np.sum(y**2),
                    -2.5 + np.sum(y**2)
                    ]
                return np.array(G).reshape(-1, 1)  
            elif keyG == 'box':
                return np.array([[-1,1],[-1,1]])
        elif keyf == 'f':
            return x[0]*y[0]**2 + x[1]*y[1]**2 + (x[0] - x[1])*y[2]**2
        elif keyf == 'g':
            g = [
                -y[0] - 1,
                -y[1] - 1,
                -y[2] - 1,
                y[0] - 1,
                y[1] - 1,
                y[2] - 1
            ]
            return np.array(g).reshape(-1, 1)  # (6,1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([
                    y[0] + x[1]*y[2]**3,
                    y[1]**2 + x[0]*y[2]**3
                ])
            elif keyxy == 'y':
                return np.array([
                    x[0],
                    2*x[1]*y[1],
                    3*x[0]*x[1]*y[2]**2
                ])
            elif keyxy == 'xx':
                return np.array([
                    [0, y[2]**3],
                    [y[2]**3, 0]
                ])
            elif keyxy == 'xy':
                return np.array([
                    [1,    0],
                    [0, 2*y[1]],
                    [3*x[1]*y[2]**2, 3*x[0]*y[2]**2]
                ])
            elif keyxy == 'yy':
                return np.array([
                    [0,       0,                    0],
                    [0,   2*x[1],                   0],
                    [0,       0, 6*x[0]*x[1]*y[2]]
                ])
        
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([
                    [-1,  0],
                    [ 0, -1],
                    [ 1,  0],
                    [ 0,  1],
                    [-2*x[0], 0],
                    [0, 0],
                    [0, 0]
                ])
            elif keyxy == 'y':
                return np.vstack([
                    np.zeros((5, 3)),
                    -2*y.reshape(1, -1),
                    2*y.reshape(1, -1)
                ])
            elif keyxy == 'xx':
                arr = np.zeros((8, 2))
                arr[5, 0] = -2
                return arr
            elif keyxy == 'xy':
                return np.zeros((21, 2))
            elif keyxy == 'yy':
                return np.vstack([
                    np.zeros((15, 3)),
                    -2*np.eye(3),
                    2*np.eye(3)
                ])
        
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([
                    y[0]**2 + y[2]**2,
                    y[1]**2 - y[2]**2
                ])
            elif keyxy == 'y':
                return np.array([
                    2*x[0]*y[0],
                    2*x[1]*y[1],
                    2*(x[0] - x[1])*y[2]
                ])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.array([
                    [2*y[0],     0],
                    [    0, 2*y[1]],
                    [2*y[2], -2*y[2]]
                ])
            elif keyxy == 'yy':
                return np.array([
                    [2*x[0],      0,               0],
                    [     0, 2*x[1],               0],
                    [     0,      0, 2*(x[0] - x[1])]
                ])
        
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((6, 2))
            elif keyxy == 'y':
                return np.vstack([
                    -np.eye(3),
                    np.eye(3)
                ])
            elif keyxy == 'xx':
                return np.zeros((12, 2))
            elif keyxy == 'xy':
                return np.zeros((18, 2))
            elif keyxy == 'yy':
                return np.zeros((18, 3))
