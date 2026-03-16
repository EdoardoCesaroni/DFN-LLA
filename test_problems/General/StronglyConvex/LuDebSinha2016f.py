import numpy as np

def LuDebSinha2016f(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    # This file provides all functions defining LuDebSinha2016f problem 
    # and their first and second order derivatives.
    # [dim_x dim_y dim_G dim_g] = [2 1 9 0]

    if keyf == 'dim':
        return 2, 1, 9, 0

    if keyxy is None:
        if keyf == 'F':
            return -x[1]
        elif keyf == 'G':
            x1 = x[0] / 20
            if keyG == None:
                return np.array([
                    2 - y, y - 4, 
                    -80 - x[0],
                    -100 - x[1], 
                    x[0] - 200,
                    x[1] - 200,
                    -y * (x1 - 2)**2 + x[1], 12.5 * y * (x1 - 5) - x[1],
                    -5 * (x1 + 4 - y) * (x1 + 8 - y) + x[1]
                ]).reshape(-1,1)            
            elif keyG == 'general':
                return np.array([
                    2 - y, y - 4, 
                    -y * (x1 - 2)**2 + x[1], 12.5 * y * (x1 - 5) - x[1],
                    -5 * (x1 + 4 - y) * (x1 + 8 - y) + x[1]
                ]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([
                    [-80,200],
                    [-100,200]])
                    
        elif keyf == 'f':
            return (x[0] - 50)**2 / 784 + (y - 2.5)**2 / 0.04
        elif keyf == 'g':
            return np.array([])  # Empty array for 'g' case
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([0, -1])
            elif keyxy == 'y':
                return 0
            elif keyxy == 'xx':
                return np.array([[0, 0], [0, 0]])
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return 0
        elif keyf == 'G':
            x1 = x[0] / 20
            if keyxy == 'x':
                return np.concatenate([
                    [0, 0], [0, 0], -np.eye(2), np.eye(2), 
                    -y * (x1 - 2) / 10, 1, 12.5 * y / 20, -1, 
                    (-10 * x1 - 60 + 10 * y) / 20, 1
                ])
            elif keyxy == 'y':
                return np.array([
                    -1, 1, 0, 0, 0, 0, -(x1 - 2)**2, 12.5 * (x1 - 5), 10 * x1 + 60 - 10 * y
                ])
            elif keyxy == 'xx':
                return np.concatenate([
                    np.zeros((12, 2)), [-y / 200, 0], [0, 0], [0, 0], [0, 0], [-1 / 40, 0], [0, 0]
                ])
            elif keyxy == 'xy':
                return np.concatenate([np.zeros((6, 2)), -(x1 - 2) / 10, 0, 12.5 / 20, 0, 1 / 2, 0])
            elif keyxy == 'yy':
                return np.concatenate([np.zeros(8), -10])
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([(x[0] - 50) / 392, 0])
            elif keyxy == 'y':
                return (y - 2.5) / 0.02
            elif keyxy == 'xx':
                return np.array([[1 / 392, 0], [0, 0]])
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return 50
        elif keyf == 'g':
            return np.array([])  # Empty array for 'g' case

  
