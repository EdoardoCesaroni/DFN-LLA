import numpy as np

def CalamaiVicente1994a(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the CalamaiVicente1994a problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 0 3]
    """
    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = 1,1,0,3
        return dim_x, dim_y, dim_G, dim_g 

    rho = 1.0   # parameter of the problem

    if keyxy is None:
        if keyf == 'F':
            return 0.5 * (x[0] - 1)**2 + 0.5 * y[0]**2
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # No constraints G
        elif keyf == 'f':
            return 0.5 * y[0] - x[0] * y[0]
        elif keyf == 'g':
            return np.array([
                x[0] - y[0] - 1,
                -x[0] - y[0] + 1,
                x[0] + y[0] - rho
            ])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([x[0] - 1])
            elif keyxy == 'y':
                return np.array([y[0]])
            elif keyxy == 'xx':
                return np.array([[1]])
            elif keyxy == 'xy':
                return np.array([[0]])
            elif keyxy == 'yy':
                return np.array([[1]])
        elif keyf == 'G':
            if keyxy in ['x', 'y', 'xx', 'xy', 'yy']:
                return np.array([])  # No constraint
        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([-y[0]])
            elif keyxy == 'y':
                return np.array([0.5 - x[0]])
            elif keyxy == 'xx':
                return np.array([[0]])
            elif keyxy == 'xy':
                return np.array([[-1]])
            elif keyxy == 'yy':
                return np.array([[0]])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[1], [-1], [1]])
            elif keyxy == 'y':
                return np.array([[-1], [-1], [1]])
            elif keyxy == 'xx':
                return np.zeros((3, 1))
            elif keyxy == 'xy':
                return np.zeros((3, 1))
            elif keyxy == 'yy':
                return np.zeros((3, 1))
