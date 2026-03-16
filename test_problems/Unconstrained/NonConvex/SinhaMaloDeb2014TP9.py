import numpy as np

def SinhaMaloDeb2014TP9(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all components defining the SinhaMaloDeb2014TP9 problem
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [10 10 0 20]
    """
    if keyf == 'dim':
        return (10, 10, 0, 20)

    if keyxy is None:
        if keyf == 'F':
            # scalar
            return np.sum((x - 1) ** 2) + np.sum(y ** 2)
        elif keyf == 'G':
            # No upper-level constraints
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            # scalar
            t = np.sqrt(np.arange(1, 11))  # shape (10,)
            yt = y / t
            a = 1 + np.sum(y ** 2) / 4000 - np.prod(np.cos(yt))
            x2 = np.sum(x ** 2)
            return np.exp(a * x2)
        elif keyf == 'g':
            # vector of shape (20, 1)
            return np.vstack((y.reshape(-1,1) - np.pi, -y.reshape(-1,1) - np.pi)).reshape(-1, 1)
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * x - 2  # shape (10,)
            elif keyxy == 'y':
                return 2 * y  # shape (10,)
            elif keyxy == 'xx':
                return 2 * np.eye(10)
            elif keyxy == 'xy':
                return np.zeros((10, 10))
            elif keyxy == 'yy':
                return 2 * np.eye(10)
        elif keyf == 'G':
            # No derivatives needed, all zero or empty
            if keyxy in ['x', 'y']:
                return np.array([]).reshape(0, 10)
            else:  # xx, xy, yy
                return np.array([]).reshape(0, 10)
        elif keyf == 'f':
            t = np.sqrt(np.arange(1, 11))  # shape (10,)
            yt = y / t
            pt = np.prod(np.cos(yt))
            a = 1 + np.sum(y ** 2) / 4000 - pt
            x2 = np.sum(x ** 2)
            f0 = np.exp(a * x2)
            if keyxy == 'x':
                return 2 * a * f0 * x
            elif keyxy == 'y':
                return x2 * f0 * (y / 2000 + pt * np.tan(yt) / t)
            elif keyxy == 'xx':
                return 2 * a * f0 * ((2 * a) * np.outer(x, x) + np.eye(10))
            elif keyxy == 'xy':
                ay = y / 2000 + pt * np.tan(yt) / t
                fy = x2 * f0 * ay
                return 2 * (np.outer(fy * a + f0 * ay, x))
            elif keyxy == 'yy':
                tt = np.tan(yt) / t
                sec_sq = (1 / np.cos(yt)) / t
                T = -pt * np.outer(tt, tt) + pt * np.diag(sec_sq ** 2)
                ay = y / 2000 + pt * tt
                return x2 ** 2 * f0 * np.outer(ay, ay) + x2 * f0 * (np.eye(10) / 2000 + T)
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((20, 10))
            elif keyxy == 'y':
                return np.vstack([
                    np.eye(10),
                    -np.eye(10)
                ])
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((200, 10))

