import numpy as np

def CalamaiVicente1994c(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the CalamaiVicente1994c problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [4 2 0 6]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [4,2,0,6]
        return dim_x, dim_y, dim_G, dim_g 

    def data():
        A = np.array([
            [197.2, 32.4, -129.6, -43.2],
            [32.4, 110.8, -43.2, -14.4],
            [-129.6, -43.2, 302.8, -32.4],
            [-43.2, -14.4, -32.4, 389.2]
        ])
        B = np.array([[100, 0], [0, 100]])
        a = np.array([-8.56, -9.52, -9.92, -16.64])
        C = np.array([[-132.4, -10.8], [-10.8, -103.6], [43.2, 14.4], [14.4, 4.8]])
        D = np.array([
            [13.24, 1.08, -4.32, -1.44],
            [1.08, 10.36, -1.44, -0.48],
            [13.24, 1.08, -4.32, -1.44],
            [1.08, 10.36, -1.44, -0.48],
            [-13.24, -1.08, 4.32, 1.44],
            [-1.08, -10.36, 1.44, 0.48]
        ])
        E = np.array([[-10, 0], [0, -10], [10, 0], [0, 10], [-10, 0], [0, -10]])
        d = np.array([-1, -1, -1.5, -3, 1, 1])
        return A, B, a, C, D, E, d

    if keyxy is None:
        if keyf == 'F':
            A, B, a, _, _, _, _ = data()
            return 0.5 * (np.dot(x.T, np.dot(A, x)) + np.dot(y.T, np.dot(B, y))) + np.dot(a.T, x) + 2
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # No constraints G
        elif keyf == 'f':
            _, B, _, C, _, _, _ = data()
            return np.dot(x.T, np.dot(C, y)) + 0.5 * np.dot(y.T, np.dot(B, y))
        elif keyf == 'g':
            _, _, _, _, D, E, d = data()
            return np.dot(D, x) + np.dot(E, y) + d
    else:
        if keyf == 'F':
            A, B, a, _, _, _, _ = data()
            if keyxy == 'x':
                return np.dot(A, x) + a
            elif keyxy == 'y':
                return np.dot(B, y)
            elif keyxy == 'xx':
                return A
            elif keyxy == 'xy':
                return np.zeros((2, 4))
            elif keyxy == 'yy':
                return B
        elif keyf == 'G':
            if keyxy in ['x', 'y', 'xx', 'xy', 'yy']:
                return np.array([])  # No constraint
        elif keyf == 'f':
            _, B, _, C, _, _, _ = data()
            if keyxy == 'x':
                return np.dot(C, y)
            elif keyxy == 'y':
                return np.dot(B, y) + np.dot(C.T, x)
            elif keyxy == 'xx':
                return np.zeros((4, 4))
            elif keyxy == 'xy':
                return C.T
            elif keyxy == 'yy':
                return B
        elif keyf == 'g':
            _, _, _, _, D, E, _ = data()
            if keyxy == 'x':
                return D
            elif keyxy == 'y':
                return E
            elif keyxy == 'xx':
                return np.zeros((24, 4))
            elif keyxy == 'xy':
                return np.zeros((12, 4))
            elif keyxy == 'yy':
                return np.zeros((12, 2))

