import numpy as np

def LamparielloSagratella2017Ex35(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function defines the LamparielloSagratella2017Ex35 bilevel problem.
    Problem dimensions: [dim_x dim_y dim_G dim_g] = [1 1 2 3]
    """
    
    if keyf == 'dim':
        return 1, 1, 2, 3

    if keyxy is None:
        if keyf == 'F':
            return x**2 + y**2
        elif keyf == 'G':
            return np.array([[-1, 1]])
        elif keyf == 'f':
            return -y
        elif keyf == 'g':
            return np.array([2*x + y - 2, -y, y - 1])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x
            elif keyxy == 'y':
                return 2 * y
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1])
            elif keyxy == 'y':
                return np.array([0, 0])
            elif keyxy == 'xx':
                return np.array([0, 0])
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return np.array([0, 0])

        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return -1
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([2, 0, 0])
            elif keyxy == 'y':
                return np.array([1, -1, 1])
            elif keyxy == 'xx':
                return np.zeros(3)
            elif keyxy == 'xy':
                return np.zeros(3)
            elif keyxy == 'yy':
                return np.zeros(3)
