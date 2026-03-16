import numpy as np

def SinhaMaloDeb2014TP3(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the SinhaMaloDeb2014TP3 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [2, 2, 3, 4]
    """
    if keyf == 'dim':
        return [2, 2, 3, 4]
    
    if keyxy is None:
        if keyf == 'F':
            return x.T @ np.diag([-1, -3]) @ x - 4 * y[0] + y[1]**2
        elif keyf == 'G':
            if keyG is None:
                return np.vstack((-x.reshape(-1,1), x[0]**2 + 2 * x[1] - 4))
            elif keyG == 'general':
                return ( x[0]**2 + 2 * x[1] - 4).reshape(-1, 1)
            elif keyG == 'box':
                return np.hstack((np.zeros((len(x),1)),np.ones((len(x),1))*(np.inf)))
            
            return 
        elif keyf == 'f':
            return 2 * x[0]**2 + y[0]**2 - 5 * y[1]
        elif keyf == 'g':
            return np.vstack((
                -y.reshape(-1, 1),
                np.array([[0, -1]]) @ x + np.array([-3, 4]) @ y + 4,
                -x[0]**2 + 2 * x[0] - x[1]**2 + np.array([2, -1]) @ y - 3
            ))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * np.diag([-1, -3]) @ x
            elif keyxy == 'y':
                return np.array([-4, 2 * y[1]])
            elif keyxy == 'xx':
                return 2 * np.diag([-1, -3])
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.diag([0, 2])
        elif keyf == 'G':
            if keyxy == 'x':
                return np.vstack((-np.eye(2), np.array([[2 * x[0], 2]])))
            elif keyxy == 'y':
                return np.zeros((3, 2))
            elif keyxy == 'xx':
                return np.vstack((np.zeros((4, 2)), np.array([[2, 0], [0, 0]])))
            elif keyxy == 'xy':
                return np.zeros((6, 2))
            elif keyxy == 'yy':
                return np.zeros((6, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([4 * x[0], 0])
            elif keyxy == 'y':
                return np.array([2 * y[0], -5])
            elif keyxy == 'xx':
                return np.array([[4, 0], [0, 0]])
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.array([[2, 0], [0, 0]])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.vstack((
                    np.zeros((2, 2)),
                    np.array([[0, -1]]),
                    np.array([[-2 * x[0] + 2, -2 * x[1]]])
                ))
            elif keyxy == 'y':
                return np.vstack((
                    -np.eye(2),
                    np.array([[-3, 4], [2, -1]])
                ))
            elif keyxy == 'xx':
                return np.vstack((
                    np.zeros((6, 2)),
                    np.array([[-2, 0], [0, -2]])
                ))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))

