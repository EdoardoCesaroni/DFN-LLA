import numpy as np

def MitsosBarton2006Ex39(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    # This file provides all functions defining MitsosBarton2006Ex39 problem 
    # and their first and second order derivatives.
    # [dim_x dim_y dim_G dim_g] = [1 1 3 2]

    if keyf == 'dim':
        return np.array([1, 1, 3, 2])

    if keyxy is None:
        if keyf == 'F':
            return x
        elif keyf == 'G':
            if keyG == None:
                return np.array([[-1, 1], [-1, 0], [1, 0]]) @ np.array([x, y]) - np.array([0, 10, 10]).reshape(-1,1)
            
            elif keyG == 'general':
                return (np.array([[-1, 1]]) @ np.array([x, y])).reshape(-1,1)

            elif keyG == 'box':
                return np.array([[-10,10]])
            
        elif keyf == 'f':
            return y**3
        elif keyf == 'g':
            return np.array([-y - 1, y - 1])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return 0
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, -1, 1])
            elif keyxy == 'y':
                return np.array([1, 0, 0])
            elif keyxy == 'xx':
                return np.zeros(3)
            elif keyxy == 'xy':
                return np.zeros(3)
            elif keyxy == 'yy':
                return np.zeros(3)
        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return 3 * y**2
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 6 * y
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([-1, 1])
            elif keyxy == 'xx':
                return np.zeros(2)
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros(2)


