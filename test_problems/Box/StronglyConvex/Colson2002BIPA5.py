import numpy as np

def Colson2002BIPA5(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the Colson2002BIPA5 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 2 1 6]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [1,2,1,6]
        return dim_x, dim_y, dim_G, dim_g 

    if keyxy is None:
        if keyf == 'F':
            return (x - y[1])**4 + (y[0] - 1)**2 + (y[0] - y[1])**2
        elif keyf == 'G':
            return np.array([[0,np.inf]])
        elif keyf == 'f':
            return 2 * x + np.exp(y[0]) + y[0]**2 + 4 * y[0] + 2 * y[1]**2 - 6 * y[1]
        elif keyf == 'g':
            return np.array([
                [6 * x[0] + y[0]**2 + np.exp(y[1]) - 15],         
                [5 * x[0] + y[0]**4 - y[1] - 25],                 
                [y[0] - 4],                                       
                [y[1] - 2],                                       
                [-y[0]],                                          
                [-y[1]]                                           
            ])

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 4 * (x - y[1])**3
            elif keyxy == 'y':
                return np.array([2 * (y[0] - 1) + 2 * (y[0] - y[1]),
                                 -4 * (x - y[1])**3 - 2 * (y[0] - y[1])])
            elif keyxy == 'xx':
                return 12 * (x - y[1])**2
            elif keyxy == 'xy':
                return np.array([0, -12 * (x - y[1])**2])
            elif keyxy == 'yy':
                return np.array([[4, -2], [-2, 12 * (x - y[1])**2 + 2]])
        elif keyf == 'G':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return np.array([0, 0])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.zeros((2, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return 2
            elif keyxy == 'y':
                return np.array([np.exp(y[0]) + 2 * y[0] + 4, 4 * y[1] - 6])
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return np.zeros(2)
            elif keyxy == 'yy':
                return np.array([[np.exp(y[0]) + 2, 0], [0, 4]])
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([6, 5, 0, 0, 0, 0])
            elif keyxy == 'y':
                return np.array([2 * y[0], np.exp(y[1]), 4 * y[0]**3 - 1, 1, -1])
            elif keyxy == 'xx':
                return np.zeros(6)
            elif keyxy == 'xy':
                return np.zeros(12)
            elif keyxy == 'yy':
                return np.array([[2, 0], [0, np.exp(y[1])], [12 * y[0]**2, 0], np.zeros((9, 2))])

