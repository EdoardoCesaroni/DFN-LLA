import numpy as np

def LuDebSinha2016a(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function defines the LuDebSinha2016a bilevel problem.

    Input:
        x     : np.array, shape (1,)
        y     : np.array, shape (1,)
        keyf  : str, one of 'F', 'G', 'f', 'g'
        keyxy : str or None, one of None, 'x', 'y', 'xx', 'xy', 'yy'

    Output:
        w : scalar or np.array depending on the request
    """
    # Problem dimensions: [dim_x dim_y dim_G dim_g] = [1 1 4 0]
    if keyf == 'dim':
        return 1, 1, 4, 0

    if keyxy is None:
        if keyf == 'F':
            a = (0.2 * y - x + 0.6) / 0.055
            return 2 - np.exp(-a ** 0.4) - 0.8 * np.exp(-((0.15 * y + x - 0.4) / 0.3) ** 2)
        elif keyf == 'G':
            if keyG == None:
                return np.array([-x, x - 1, -y, y - 2]).reshape(-1,1)
            
            elif keyG == 'general':
                return np.array([-y, y - 2]).reshape(-1,1)

            elif keyG == 'box':
                return np.array([[0,1]])
            
        elif keyf == 'f':
            a = (1.5 * y - x) / 0.055
            return 2 - np.exp(-a ** 0.4) - 0.8 * np.exp(-((2 * y + x - 3) / 0.5) ** 2)
        elif keyf == 'g':
            return np.array([])  # Empty array for 'g'
    else:
        if keyf == 'F':
            p1 = np.array([-1, 0.2, 0.6, 0.055, 0.4])
            p2 = np.array([1, 0.15, -0.4, 0.3, 2])
            if keyxy == 'x':
                return -Df(x, y, p1, 'x') - 0.8 * Df(x, y, p2, 'x')
            elif keyxy == 'y':
                return -Df(x, y, p1, 'y') - 0.8 * Df(x, y, p2, 'y')
            elif keyxy == 'xx':
                return -Df(x, y, p1, 'xx') - 0.8 * Df(x, y, p2, 'xx')
            elif keyxy == 'xy':
                return -Df(x, y, p1, 'xy') - 0.8 * Df(x, y, p2, 'xy')
            elif keyxy == 'yy':
                return -Df(x, y, p1, 'yy') - 0.8 * Df(x, y, p2, 'yy')
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([-1, 1, 0, 0])
            elif keyxy == 'y':
                return np.array([0, 0, -1, 1])
            elif keyxy == 'xx':
                return np.zeros(4)
            elif keyxy == 'xy':
                return np.zeros(4)
            elif keyxy == 'yy':
                return np.zeros(4)
        elif keyf == 'f':
            p1 = np.array([-1, 1.5, 0, 0.055, 0.4])
            p2 = np.array([1, 2, -3, 0.5, 2])
            if keyxy == 'x':
                return -Df(x, y, p1, 'x') - 0.8 * Df(x, y, p2, 'x')
            elif keyxy == 'y':
                return -Df(x, y, p1, 'y') - 0.8 * Df(x, y, p2, 'y')
            elif keyxy == 'xx':
                return -Df(x, y, p1, 'xx') - 0.8 * Df(x, y, p2, 'xx')
            elif keyxy == 'xy':
                return -Df(x, y, p1, 'xy') - 0.8 * Df(x, y, p2, 'xy')
            elif keyxy == 'yy':
                return -Df(x, y, p1, 'yy') - 0.8 * Df(x, y, p2, 'yy')
        elif keyf == 'g':
            return np.array([])  # Empty array for 'g'



def Df(x, y, par, keyxy):
    """
    This function computes the derivative of the function defined by `par`.

    Input:
        x     : np.array, shape (1,)
        y     : np.array, shape (1,)
        par   : np.array, parameters for the derivative
        keyxy : str, one of 'x', 'y', 'xx', 'xy', 'yy'

    Output:
        w : scalar or np.array depending on the keyxy
    """
    a = par[0]
    b = par[1]
    c = par[2]
    d = par[3]
    k = par[4]
    g = (a * x + b * y + c) / d

    gk = g ** k
    gk1 = (g + 1e-14) ** (k - 1)
    gk2 = (g + 1e-14) ** (k - 2)

    gx = a / d
    gy = b / d
    f = np.exp(-gk)

    if keyxy == 'x':
        return (-k * gx) * f * gk1
    elif keyxy == 'y':
        return (-k * gy) * f * gk1
    elif keyxy == 'xx':
        fx = (-k * gx) * f * gk1
        return (-k * gx) * (fx * gk1 + (k - 1) * gx * f * gk2)
    elif keyxy == 'xy':
        fy = (-k * gy) * f * gk1
        return (-k * gx) * (fy * gk1 + (k - 1) * gy * f * gk2)
    elif keyxy == 'yy':
        fy = (-k * gy) * f * gk1
        return (-k * gy) * (fy * gk1 + (k - 1) * gy * f * gk2)


