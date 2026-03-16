import numpy as np

def HenrionSurowiec2011(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function defines the HenrionSurowiec2011 problem and its first and second order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [1, 1, 0, 0]

    Parameters:
        x (np.array): array of shape (1,)
        y (np.array): array of shape (1,)
        keyf (str): 'F', 'G', 'f', or 'g'
        keyxy (str or None): 'x', 'y', 'xx', 'xy', or 'yy'

    Returns:
        w: value or derivative
    """
    
    c = 0

    if keyf == 'dim':
        return 1, 1, 0, 0

    if keyxy is None:
        if keyf == 'F':
            return x[0]**2 + c * y[0]
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return (y[0] / 2 - x[0]) * y[0]
        elif keyf == 'g':
            return np.array([])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x[0]
            elif keyxy == 'y':
                return c
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 0

        elif keyf == 'G':
            return []

        elif keyf == 'f':
            if keyxy == 'x':
                return -y[0]
            elif keyxy == 'y':
                return y[0] - x[0]
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return -1
            elif keyxy == 'yy':
                return 1

        elif keyf == 'g':
            return []

   
