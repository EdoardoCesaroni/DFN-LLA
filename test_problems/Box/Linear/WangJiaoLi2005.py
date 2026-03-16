import numpy as np

def WangJiaoLi2005(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining WangJiaoLi05 problem 
    and their first and second order derivatives.
    
    [dim_x dim_y dim_G dim_g] = [1 2 2 2]

    Here the dimension of G is 2, because we have two bound for the upper level variable.
    """
    if keyf == 'dim':
        return 1, 2, 2, 2
    
    if keyxy is None:
        if keyf == 'F':
            return -100 * x[0] - 1000 * y[0]
        
        elif keyf == 'G':
            return np.array([[0,1]]) 
        
        elif keyf == 'f':
            return -y[0] - y[1]
        
        elif keyf == 'g':
            g = np.array([x[0] + y[0] - y[1] - 1, y[0] + y[1] - 1])
            return g.reshape((2, 1))  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -100
            elif keyxy == 'y':
                return np.array([-1000, 0])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1])
            elif keyxy == 'y':
                return np.zeros((2, 2))
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((4, 1))
            elif keyxy == 'yy':
                return np.zeros((4, 2))

        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return np.array([-1, -1])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([1, 0])
            elif keyxy == 'y':
                return np.array([[1, -1], [1, 1]])
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((4, 1))
            elif keyxy == 'yy':
                return np.zeros((4, 2))

