import numpy as np

def ShimizuAiyoshi1981Ex1(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the ShimizuAiyoshi1981Ex1 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 3, 3]
    """
    if keyf == 'dim':
        return np.array([1, 1, 3, 3])
    
    if keyxy is None:
        if keyf == 'F':
            return x**2 + (y - 10)**2
        elif keyf == 'G':
            if keyG == None:
                return np.array([x - 15, -x + y, -x]).reshape(-1, 1)
            
            elif keyG == 'general':
                return np.array([-x + y]).reshape(-1, 1)

            elif keyG == 'box':
                return np.array([[0,15]])
        elif keyf == 'f':
            return (x + 2 * y - 30)**2
        elif keyf == 'g':
            return np.array([x + y - 20, y - 20, -y]).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x
            elif keyxy == 'y':
                return 2 * (y - 10)
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([1, -1, -1]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([0, 1, 0]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((3, 1))
        elif keyf == 'f':
            if keyxy == 'x':
                return 2 * (x + 2 * y - 30)
            elif keyxy == 'y':
                return 4 * (x + 2 * y - 30)
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 4
            elif keyxy == 'yy':
                return 8
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([1, 0, 0]).reshape(-1, 1)
            elif keyxy == 'y':
                return np.array([1, 1, -1]).reshape(-1, 1)
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((3, 1))


