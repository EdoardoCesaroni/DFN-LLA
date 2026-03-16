import numpy as np

def CandlerTownsley1982(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This file provides all functions defining CandlerTownsley1982 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 3 2 6]
    """

    if keyxy is None:
        if keyf == 'dim':
            return 2, 3, 2, 6

        elif keyf == 'F':
            return -np.dot(np.array([8, 4]), x) + np.dot(np.array([4, -40, -4]), y)

        elif keyf == 'G':
            return np.array([[0,np.inf], [0,np.inf]])   # (dim_G, 1)

        elif keyf == 'f':
            return np.dot(np.array([1, 2]), x) + np.dot(np.array([1, 1, 2]), y)

        elif keyf == 'g':
            # g(x,y) = A_x * x + A_y * y + b
            A_x = np.array([[0, 0], [2, 0], [0, 2], [0, 0], [0, 0], [0, 0]])
            A_y = np.array([[-1, 1, 1], [-1, 2, -0.5], [2, -1, -0.5], [-1, 0, 0], [0, -1, 0], [0, 0, -1]])
            b = np.array([1, 1, 1, 0, 0, 0])
            g = np.dot(A_x, x) + np.dot(A_y, y) - b
            return g  # (dim_g, 1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return np.array([-8, -4])  # (2, 1)
            elif keyxy == 'y':
                return np.array([4, -40, -4])  # (3, 1)
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((3, 2))
            elif keyxy == 'yy':
                return np.zeros((3, 3))

        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([[-1, 0], [0, -1]])  # (2, 2)
            elif keyxy == 'y':
                return np.zeros((2, 3))
            elif keyxy == 'xx':
                return np.zeros((4, 2))
            elif keyxy == 'xy':
                return np.zeros((6, 2))
            elif keyxy == 'yy':
                return np.zeros((6, 3))

        elif keyf == 'f':
            if keyxy == 'x':
                return np.array([1, 2])  # (2, 1)
            elif keyxy == 'y':
                return np.array([1, 1, 2])  # (3, 1)
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return np.zeros((3, 2))
            elif keyxy == 'yy':
                return np.zeros((3, 3))

        elif keyf == 'g':
            if keyxy == 'x':
                return np.array([[0, 0], [2, 0], [0, 2], [0, 0], [0, 0], [0, 0]])  # (6, 2)
            elif keyxy == 'y':
                return np.array([[-1, 1, 1], [-1, 2, -0.5], [2, -1, -0.5], [-1, 0, 0]])  # (6, 3)
            elif keyxy == 'xx':
                return np.zeros((12, 2))
            elif keyxy == 'xy':
                return np.zeros((18, 2))
            elif keyxy == 'yy':
                return np.zeros((18, 3))
