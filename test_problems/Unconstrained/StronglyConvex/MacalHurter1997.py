import numpy as np

def MacalHurter1997(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    # This file provides all functions defining MacalHurter1997 problem 
    # and their first and second order derivatives.
    # [dim_x dim_y dim_G dim_g] = [1 1 0 0]

    if keyf == 'dim':
        return np.array([1, 1, 0, 0])

    if keyxy is None:
        if keyf == 'F':
            return (x - 1)**2 + (y - 1)**2
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))  # Empty array for 'G' case
        elif keyf == 'f':
            return 0.5 * y**2 + 500 * y - 50 * x * y
        elif keyf == 'g':
            return np.array([])  # Empty array for 'g' case
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x - 1)
            elif keyxy == 'y':
                return 2 * (y - 1)
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([])  # Empty array for 'x' case
            elif keyxy == 'y':
                return np.array([])  # Empty array for 'y' case
            elif keyxy == 'xx':
                return np.array([])  # Empty array for 'xx' case
            elif keyxy == 'xy':
                return np.array([])  # Empty array for 'xy' case
            elif keyxy == 'yy':
                return np.array([])  # Empty array for 'yy' case
        elif keyf == 'f':
            if keyxy == 'x':
                return -50 * y
            elif keyxy == 'y':
                return y + 500 - 50 * x
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return -50
            elif keyxy == 'yy':
                return 1
        elif keyf == 'g':
            return np.array([])  # Empty array for 'g' case

  
