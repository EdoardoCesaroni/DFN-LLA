import numpy as np

def CalveteGale1999P1(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the CalveteGale1999P1 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 3 2 6]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [2,3,2,6]
        return dim_x, dim_y, dim_G, dim_g 

    if keyxy is None:
        if keyf == 'F':
            return -8 * x[0] - 4 * x[1] + 4 * y[0] - 40 * y[1] - 4 * y[2]
        elif keyf == 'G':
            return np.array([
                [0,np.inf],  
                [0,np.inf]   
            ])
        elif keyf == 'f':
            numerator = 1 + x[0] + x[1] + 2 * y[0] - y[1] + y[2]
            denominator = 6 + 2 * x[0] + y[0] + y[1] - 3 * y[2]
            return numerator / denominator
        elif keyf == 'g':
            return np.array([
                [-y[0]],  
                [-y[1]],  
                [-y[2]],  
                [-y[0] + y[1] + y[2] - 1],                                 
                [2 * x[0] - y[0] + 2 * y[1] - 0.5 * y[2] - 1],             
                [2 * x[1] + 2 * y[0] - y[1] - 0.5 * y[2] - 1]              
        ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([-8, -4])
            elif keyxy == 'y':
                return np.array([4, -40, -4])
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((3, 2))
            elif keyxy == 'yy':
                return np.zeros((3, 3))
        elif keyf == 'G':
            if keyxy == 'x':
                return -np.eye(2)
            elif keyxy == 'y':
                return np.zeros((2, 3))
            elif keyxy == 'xx':
                return np.zeros((4, 2))
            elif keyxy == 'xy':
                return np.zeros((6, 2))
            elif keyxy == 'yy':
                return np.zeros((6, 3))
        elif keyf == 'f':
            a = np.array([1, 1])
            b = np.array([2, -1, 1])
            c = np.array([2, 0])
            d = np.array([1, 1, -3])
            p = 1 + np.dot(a, x) + np.dot(b, y)
            q = 6 + np.dot(c, x) + np.dot(d, y)
            f0 = p / q
            if keyxy == 'x':
                return f0 * (a / p - c / q)
            elif keyxy == 'y':
                return f0 * (b / p - d / q)
            elif keyxy == 'xx':
                return f0 * np.outer(a / p - c / q, a / p - c / q) + f0 * (-np.outer(a, a) / p**2 + np.outer(c, c) / q**2)
            elif keyxy == 'xy':
                return f0 * np.outer(b / p - d / q, a / p - c / q) + f0 * (-np.outer(b, a) / p**2 + np.outer(d, c) / q**2)
            elif keyxy == 'yy':
                return f0 * np.outer(b / p - d / q, b / p - d / q) + f0 * (-np.outer(b, b) / p**2 + np.outer(d, d) / q**2)
        elif keyf == 'g':
            if keyxy == 'x':
                return np.block([[np.zeros((4, 2))], [2, 0], [0, 2]])
            elif keyxy == 'y':
                return np.block([[-np.eye(3)], [-1, 1, 1], [-1, 2, -0.5], [2, -1, -0.5]])
            elif keyxy == 'xx':
                return np.zeros((12, 2))
            elif keyxy == 'xy':
                return np.zeros((18, 2))
            elif keyxy == 'yy':
                return np.zeros((18, 3))

