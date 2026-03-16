import numpy as np

def Mirrlees1999(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    # This file provides all functions defining Mirrlees1999 problem 
    # and their first and second order derivatives.
    # [dim_x dim_y dim_G dim_g] = [1 1 0 2]

    if keyf == 'dim': 
        return [1, 1, 0, 2]

    if keyxy is None:
        if keyf == 'F':
            return (x - 2)**2 + (y - 1)**2
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            return -x * np.exp(-(y + 1)**2) - np.exp(-(y - 1)**2)
        elif keyf == 'g':
            return np.array([y - 2, -y - 2])
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x - 2)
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
                return -np.exp(-(y + 1)**2)
            elif keyxy == 'y':
                return 2 * x * (y + 1) * np.exp(-(y + 1)**2) + 2 * (y - 1) * np.exp(-(y - 1)**2)
            elif keyxy == 'xx':
                return 0
            elif keyxy == 'xy':
                return 2 * (y + 1) * np.exp(-(y + 1)**2)
            elif keyxy == 'yy':
                return 2 * np.exp(-(y - 1)**2) + 2 * np.exp(-(y + 1)**2) * x - 4 * np.exp(-(y - 1)**2) * (y - 1)**2 - 4 * np.exp(-(y + 1)**2) * x * (y + 1)**2
        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([0, 0])
            elif keyxy == 'y':
                return np.array([1, -1])
            elif keyxy == 'xx':
                return np.array([0, 0])
            elif keyxy == 'xy':
                return np.array([0, 0])
            elif keyxy == 'yy':
                return np.array([0, 0])

