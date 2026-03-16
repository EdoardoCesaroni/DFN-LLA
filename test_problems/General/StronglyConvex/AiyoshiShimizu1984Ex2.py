import numpy as np

def AiyoshiShimizu1984Ex2(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [2,2,5,6]
        return dim_x, dim_y, dim_G, dim_g 

    if keyxy is None:
        if keyf == 'F':
            return 2*x[0] + 2*x[1] - 3*y[0] - 3*y[1] - 60
        elif keyf == 'G':
            if keyG is None:
                return np.array([x[0] + x[1] + y[0] - 2*y[1] - 40, 
                                x[0] - 50, 
                                x[1] - 50, 
                                -x[0], 
                                -x[1]]).reshape(-1, 1)
            elif keyG == 'general': 
                return np.array([x[0] + x[1] + y[0] - 2*y[1] - 40]).reshape(-1, 1)
            elif keyG == 'box':
                return np.array([ 
                                [0,50], 
                                [0,50]])
                
        elif keyf == 'f':
            return (y[0] - x[0] + 20)**2 + (y[1] - x[1] + 20)**2
        elif keyf == 'g':
            return np.array([2*y[0] - x[0] + 10, 2*y[1] - x[1] + 10, -y[0] - 10, -y[1] - 10, y[0] - 20, y[1] - 20])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([2, 2])
            elif keyxy == 'y':
                return np.array([-3, -3])
            else:
                return np.zeros((2, 2))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[1, 1], [1, 0], [0, 1], [-1, 0], [0, -1]])
            elif keyxy == 'y':
                return np.array([[1, -2], [0, 0], [0, 0], [0, 0], [0, 0]])
            else:
                return np.zeros((10, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([-2*(y[0] - x[0] + 20), -2*(y[1] - x[1] + 20)])
            elif keyxy == 'y':
                return np.array([2*(y[0] - x[0] + 20), 2*(y[1] - x[1] + 20)])
            elif keyxy == 'xx':
                return np.array([[2, 0], [0, 2]])
            elif keyxy == 'xy':
                return np.array([[-2, 0], [0, -2]])
            elif keyxy == 'yy':
                return np.array([[2, 0], [0, 2]])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[-1, 0], [0, -1], [0, 0], [0, 0], [0, 0], [0, 0]])
            elif keyxy == 'y':
                return np.array([[2, 0], [0, 2], [-1, 0], [0, -1], [1, 0], [0, 1]])
            else:
                return np.zeros((12, 2))