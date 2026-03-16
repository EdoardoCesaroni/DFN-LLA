import numpy as np

def LamparielloSagratella2017Ex33(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function defines the LamparielloSagratella2017Ex33 bilevel problem.
    Problem dimensions: [dim_x dim_y dim_G dim_g] = [1 2 1 3]
    """
    
    if keyf == 'dim':
        return 1, 2, 1, 3

    if keyxy is None:
        if keyf == 'F':
            return x[0]**2 + (np.sum(y))**2
        elif keyf == 'G':
            return np.array([[0.5,np.inf]])
        elif keyf == 'f':
            return y[0]
        elif keyf == 'g':
            return np.array([1 - x[0] - np.sum(y), -y[0], -y[1]])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x[0]  # Updated to use x[0]
            elif keyxy == 'y':
                return 2 * np.sum(y) * np.array([1, 1])
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return 2 * np.ones((2, 2))

        elif keyf == 'G':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.zeros((1, 2))
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros((2, 1))
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'f':
            if keyxy == 'x':
                return 0
            elif keyxy == 'y':
                return np.array([1, 0])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return np.zeros((2, 2))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([-1, 0, 0])
            elif keyxy == 'y':
                return np.concatenate([[-1, -1], [-np.eye(2)]])
            elif keyxy == 'xx':
                return np.zeros((3, 1))
            elif keyxy == 'xy':
                return np.zeros((6, 1))
            elif keyxy == 'yy':
                return np.zeros((6, 2))
