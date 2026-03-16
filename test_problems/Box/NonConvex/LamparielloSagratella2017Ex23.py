import numpy as np

def LamparielloSagratella2017Ex23(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function defines the LamparielloSagratella2017Ex23 bilevel problem.
    Problem dimensions: [dim_x dim_y dim_G dim_g] = [1 2 2 2]
    """

    if keyf == 'dim':
        return 1, 2, 2, 2

    if keyxy is None:
        if keyf == 'F':
            return x
        elif keyf == 'G':
            return np.array([[-1,1]]) 
        elif keyf == 'f':
            return (x - y[0])**2 + (y[1] + 1)**2
        elif keyf == 'g':
            g = np.array([y[0]**3 - y[1], -y[1]])
            return g
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 1
            elif keyxy == 'y':
                return np.array([0, 0])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([0, 0])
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

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([3 * y[0]**2 - 1, 0, -1])
            elif keyxy == 'xx':
                return np.zeros((2, 1))
            elif keyxy == 'xy':
                return np.zeros((4, 1))
            elif keyxy == 'yy':
                return np.array([[6 * y[0], 0], [0, 0], [0, 0], [0, 0]])

