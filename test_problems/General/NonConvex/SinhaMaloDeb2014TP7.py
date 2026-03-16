import numpy as np

def SinhaMaloDeb2014TP7(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the SinhaMaloDeb2014TP7 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [2, 2, 4, 4]
    """
    if keyf == 'dim':
        return np.array([2, 2, 4, 4])

    if keyxy is None:
        if keyf == 'F':
            return -(x[0] + y[0]) * (x[1] + y[1]) / (1 + np.sum(x * y))
        elif keyf == 'G':
            if keyG == None:
                return np.vstack((-x.reshape(-1, 1), np.array([[1, -1]]) @ x.reshape(-1, 1), np.sum(x**2) - 100))
            
            elif keyG == 'general':
                return np.vstack((np.array([[1, -1]]) @ x.reshape(-1, 1), np.sum(x**2) - 100))

            elif keyG == 'box':
                return np.array([[0,np.inf],[0,np.inf]])
            
        elif keyf == 'f':
            return (x[0] + y[0]) * (x[1] + y[1]) / (1 + np.sum(x * y))
        elif keyf == 'g':
            return np.vstack((-y.reshape(-1, 1), y.reshape(-1, 1) - x.reshape(-1, 1)))
    else:
        if keyf == 'F':
            A = np.array([[0, 1], [1, 0]])
            z = x + y
            xy = 1 + np.sum(x * y)
            f0 = (x[0] + y[0]) * (x[1] + y[1]) / xy
            if keyxy == 'x':
                return -(A @ z - f0 * y) / xy
            elif keyxy == 'y':
                return -(A @ z - f0 * x) / xy
            elif keyxy == 'xx':
                fx = (A @ z - f0 * y) / xy
                return -(A - fx @ y.reshape(1, -1) - y.reshape(-1, 1) @ fx.reshape(1, -1)) / xy
            elif keyxy == 'xy':
                fx = (A @ z - f0 * y) / xy
                fy = (A @ z - f0 * x) / xy
                return -(A - fy @ y.reshape(1, -1) - x.reshape(-1, 1) @ fx.reshape(1, -1) - f0 * np.eye(2)) / xy
            elif keyxy == 'yy':
                fy = (A @ z - f0 * x) / xy
                return -(A - fy @ x.reshape(1, -1) - x.reshape(-1, 1) @ fy.reshape(1, -1)) / xy
        elif keyf == 'G':
            if keyxy == 'x':
                return np.vstack((-np.eye(2), np.array([[1, -1]]), 2 * x.reshape(-1, 1)))
            elif keyxy == 'y':
                return np.zeros((4, 2))
            elif keyxy == 'xx':
                return np.vstack((np.zeros((6, 2)), 2 * np.eye(2)))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))
        elif keyf == 'f':
            A = np.array([[0, 1], [1, 0]])
            z = x + y
            xy = 1 + np.sum(x * y)
            f0 = (x[0] + y[0]) * (x[1] + y[1]) / xy
            if keyxy == 'x':
                return (A @ z - f0 * y) / xy
            elif keyxy == 'y':
                return (A @ z - f0 * x) / xy
            elif keyxy == 'xx':
                fx = (A @ z - f0 * y) / xy
                return (A - fx @ y.reshape(1, -1) - y.reshape(-1, 1) @ fx.reshape(1, -1)) / xy
            elif keyxy == 'xy':
                fx = (A @ z - f0 * y) / xy
                fy = (A @ z - f0 * x) / xy
                return (A - fy @ y.reshape(1, -1) - x.reshape(-1, 1) @ fx.reshape(1, -1) - f0 * np.eye(2)) / xy
            elif keyxy == 'yy':
                fy = (A @ z - f0 * x) / xy
                return (A - fy @ x.reshape(1, -1) - x.reshape(-1, 1) @ fy.reshape(1, -1)) / xy
        elif keyf == 'g':
            if keyxy == 'x':
                return np.vstack((np.zeros((2, 2)), -np.eye(2)))
            elif keyxy == 'y':
                return np.vstack((-np.eye(2), np.eye(2)))
            elif keyxy == 'xx':
                return np.zeros((8, 2))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))


