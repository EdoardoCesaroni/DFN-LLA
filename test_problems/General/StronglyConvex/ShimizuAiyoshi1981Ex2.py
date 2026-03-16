import numpy as np

def ShimizuAiyoshi1981Ex2(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the ShimizuAiyoshi1981Ex2 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [2, 2, 3, 4]
    """
    if keyf == 'dim':
        return np.array([2, 2, 3, 4])
        
    if keyxy is None:
        if keyf == 'F':
            return np.sum((x - np.array([30, 20]))**2) + np.dot(np.array([-20, 20]), y)
        elif keyf == 'G':
            if keyG == None:
                return np.array([
                    -np.dot(np.array([1, 2]), x) + 30,
                    np.dot(np.array([1, 1]), x) - 25,
                    np.dot(np.array([0, 1]), x) - 15
                ]).reshape(-1, 1)            
            elif keyG == 'general':
                return np.array([
                    -np.dot(np.array([1, 2]), x) + 30,
                    np.dot(np.array([1, 1]), x) - 25,
                ]).reshape(-1, 1)
            elif keyG == 'box':
                return np.array([[-np.inf,np.inf],[-np.inf,15]])
        elif keyf == 'f':
            return np.sum((x - y)**2)
        elif keyf == 'g':
            return np.vstack((y.reshape(-1, 1) - 10, -y.reshape(-1, 1)))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x - np.array([30, 20]))
            elif keyxy == 'y':
                return np.array([-20, 20])
            elif keyxy == 'xx':
                return 2 * np.eye(2)
            elif keyxy == 'xy':
                return np.zeros((2, 2))
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([
                    [-1, -2],
                    [1, 1],
                    [0, 1]
                ])
            elif keyxy == 'y':
                return np.zeros((3, 2))
            elif keyxy == 'xx':
                return np.zeros((6, 2))
            elif keyxy == 'xy':
                return np.zeros((6, 2))
            elif keyxy == 'yy':
                return np.zeros((6, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return 2 * (x - y)
            elif keyxy == 'y':
                return 2 * (y - x)
            elif keyxy == 'xx':
                return 2 * np.eye(2)
            elif keyxy == 'xy':
                return -2 * np.eye(2)
            elif keyxy == 'yy':
                return 2 * np.eye(2)
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((4, 2))
            elif keyxy == 'y':
                return np.vstack((np.eye(2), -np.eye(2)))
            elif keyxy == 'xx':
                return np.zeros((8, 2))
            elif keyxy == 'xy':
                return np.zeros((8, 2))
            elif keyxy == 'yy':
                return np.zeros((8, 2))


