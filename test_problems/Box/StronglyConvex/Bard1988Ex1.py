import numpy as np

def Bard1988Ex1(x, y, keyf, keyxy=None):
    """
    This function provides all functions defining the Bard1988Ex1 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [1 1 1 4]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [1,1,1,4]
        return dim_x, dim_y, dim_G, dim_g 
    
    # Case where keyxy is not provided
    if keyxy is None:
        if keyf == 'F':
            return (x - 5) ** 2 + (2 * y + 1) ** 2
        elif keyf == 'G':
            return np.array([[0,np.inf]])
        elif keyf == 'f':
            return (y - 1) ** 2 - 1.5 * x * y
        elif keyf == 'g':
            return np.array([-3 * x + y + 3, x - 0.5 * y - 4, x + y - 7, -y])
    
    # Case where keyxy is provided
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x - 5)
            elif keyxy == 'y':
                return 4 * (2 * y + 1)
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 8
        elif keyf == 'G':
            if keyxy == 'x':
                return -1
            elif keyxy == 'y':
                return 0
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0
        elif keyf == 'f':
            if keyxy == 'x':
                return -1.5 * y
            elif keyxy == 'y':
                return 2 * (y - 1) - 1.5 * x
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return -1.5
            elif keyxy == 'yy':
                return 2
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([-3, 1, 1, 0])
            elif keyxy == 'y':
                return np.array([1, -0.5, 1, -1])
            elif keyxy == 'xx':
                return np.zeros(4)
            elif keyxy == 'xy':
                return np.zeros(4)
            elif keyxy == 'yy':
                return np.zeros(4)
