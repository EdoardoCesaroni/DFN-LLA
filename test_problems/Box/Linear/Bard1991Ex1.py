import numpy as np

def Bard1991Ex1(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the Bard1991Ex1 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 2 2 3]
    """
    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [1,2,2,3]
        return dim_x, dim_y, dim_G, dim_g 

    if keyxy is None:
        if keyf == 'F':
            return x[0] + y[1]
        elif keyf == 'G':
            return np.array([[2, 4]])
        elif keyf == 'f':
            return 2 * y[0] + x[0] * y[1]
        elif keyf == 'g':
            return np.array([
                x[0] - y[0] - y[1] + 4,
                -y[0],
                -y[1]
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([1])
            elif keyxy == 'y':
                return np.array([0, 1])
            elif keyxy == 'xx':
                return np.array([[0]])
            elif keyxy == 'xy':
                return np.array([[0, 0]])
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[-1], [1]])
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
                return np.array([y[1]])
            elif keyxy == 'y':
                return np.array([2, x[0]])
            elif keyxy == 'xx':
                return np.array([[0]])
            elif keyxy == 'xy':
                return np.array([[0, 1]])
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[1], [0], [0]])
            elif keyxy == 'y':
                return np.vstack([
                    np.array([[-1, -1]]),
                    -np.eye(2)
                ])
            elif keyxy == 'xx':
                return np.zeros((3, 1))
            elif keyxy == 'xy':
                return np.zeros((6, 1))
            elif keyxy == 'yy':
                return np.zeros((6, 2))
