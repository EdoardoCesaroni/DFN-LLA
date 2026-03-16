import numpy as np

def CalamaiVicente1994b(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the CalamaiVicente1994b problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [4 2 0 6]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [4,2,0,6]
        return dim_x, dim_y, dim_G, dim_g 

    def data():
        A = np.vstack([np.eye(2), np.eye(2), -np.eye(2)])
        B = np.vstack([-np.eye(2), np.eye(2), -np.eye(2)])
        b = np.array([-1, -1, -1.5, -3, 1, 1])
        return A, B, b

    if keyxy is None:
        if keyf == 'F':
            return 0.5 * np.sum((x - 1)**2) + 0.5 * np.sum(y**2)
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # No constraints G
        elif keyf == 'f':
            return 0.5 * np.sum(y**2) - np.dot(np.array([x[0], x[1]]), y)
        elif keyf == 'g':
            return np.array([
                x[0] - y[0] - 1,          
                -x[0] - y[0] + 1,
                x[1] - y[1] - 1,          
                -x[1] - y[1] + 1,          
                x[0] + y[1] - 1.5,         
                x[0] + y[1] - 3])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return x - 1
            elif keyxy == 'y':
                return y
            elif keyxy == 'xx':
                return np.eye(4)
            elif keyxy == 'xy':
                return np.zeros((2, 4))
            elif keyxy == 'yy':
                return np.eye(2)
        elif keyf == 'G':
            if keyxy in ['x', 'y', 'xx', 'xy', 'yy']:
                return np.array([])  # No constraint
        elif keyf == 'f':
            if keyxy == 'x':
                return -np.vstack([y, np.zeros(2), np.zeros(2)])
            elif keyxy == 'y':
                return y - np.array([x[0], x[1]])
            elif keyxy == 'xx':
                return np.zeros((4, 4))
            elif keyxy == 'xy':
                return np.vstack([-np.eye(2), np.zeros((2, 2))])
            elif keyxy == 'yy':
                return np.eye(2)
        elif keyf == 'g':
            if keyxy == 'x':
                A, _, _ = data()
                return np.hstack([A, np.zeros((6, 2))])
            elif keyxy == 'y':
                _, B, _ = data()
                return B
            elif keyxy == 'xx':
                return np.zeros((24, 4))
            elif keyxy == 'xy':
                return np.zeros((12, 4))
            elif keyxy == 'yy':
                return np.zeros((12, 2))
