import numpy as np

def LuDebSinha2016c(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function defines the LuDebSinha2016c problem and computes the first and second order derivatives.
    """
    
    if keyf == 'dim':
        return 1, 1, 4, 0
    
    if keyxy is None:
        if keyf == 'F':
            a = (0.2 * y - x + 0.6) / 0.055
            return 2 - np.exp(-((a**4)**(0.1))) - 0.8 * np.exp(-((0.15 * y + x - 0.4) / 0.3)**2)
        elif keyf == 'G':
            if keyG == None:
                return np.array([-x, x - 1, -y, y - 2]).reshape(-1,1)
            
            elif keyG == 'general':
                return np.array([-y, y - 2]).reshape(-1,1)

            elif keyG == 'box':
                return np.array([[0,1]])
        elif keyf == 'f':
            return (x - 0.5)**2 + (y - 1)**2
        elif keyf == 'g':
            return np.array([])  # No constraints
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
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros(4)

        elif keyf == 'f':
            if keyxy == 'x':
                return 2 * (x - 0.5)
            elif keyxy == 'y':
                return 2 * (y - 1)
            elif keyxy == 'xx':
                return 2
            elif keyxy == 'xy':
                return 0
            elif keyxy == 'yy':
                return 2

        elif keyf == 'g':
            return np.array([])
        

def Df(x, y, par, keyxy):
    """
    This helper function computes the derivatives required for the 'f' function.

    Parameters:
    x (float): Variable x
    y (float): Variable y
    par (np.ndarray): Array of parameters [a, b, c, d, k]
    keyxy (str): The derivative specification ('x', 'y', 'xx', 'xy', 'yy')

    Returns:
    float or np.ndarray: The computed derivative
    """

    a = par[0]
    b = par[1]
    c = par[2]
    d = par[3]
    k = par[4]
    
    g = (a * x + b * y + c) / d

    gk = g**k
    gk1 = (g + 1e-14)**(k - 1)
    gk2 = (g + 1e-14)**(k - 2)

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


