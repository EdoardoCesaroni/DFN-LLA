import numpy as np

def MitsosBarton2006Ex328(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This file provides all functions defining MitsosBarton2006Ex328 problem 
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [5 5 13 13]
    """

    if keyf == 'dim':
        return np.array([5, 5, 13, 13])

    if keyxy is None:
        if keyf == 'F':
            return -np.sum(x**2 + y**2)
        
        elif keyf == 'G':
            if keyG == None:
                G = np.concatenate([
                    -x - 1,
                    x - 1,
                    [y[0]*y[1] - x[0]],
                    [x[0] - np.exp(x[1]) + y[2]],
                    [x[1] * (y[0]**2)]
                ])
                return G.reshape(-1, 1)  # (13,1)
            
            elif keyG == 'general':
                G = np.concatenate([
                    [y[0]*y[1] - x[0]],
                    [x[0] - np.exp(x[1]) + y[2]],
                    [x[1] * (y[0]**2)]
                ])
                return G.reshape(-1, 1)  # (13,1)

            elif keyG == 'box':
                    return np.hstack((np.ones((len(x),1))*(-1),np.ones((len(x),1))))
        
        
        elif keyf == 'f':
            return (
                y[0]**3
                + (x[0] + x[1]) * y[1]**2
                + 0.1 * y[2]
                + (y[3]**2 + y[4]**2) * x[2] * x[3] * x[4]
            )
        
        elif keyf == 'g':
            g = np.concatenate([
                -y - 1,
                 y - 1,
                [y[0]*y[1] - 0.3],
                [x[0] - 0.2 - y[2]**2],
                [-np.exp(y[2]) + y[3]*y[4] - 0.1]
            ])
            return g.reshape(-1, 1)  # (13,1)

    else:
        if keyf == 'F':
            if keyxy == 'x':
                return -2 * x
            elif keyxy == 'y':
                return -2 * y
            elif keyxy == 'xx':
                return -2 * np.eye(5)
            elif keyxy == 'xy':
                return np.zeros((5, 5))
            elif keyxy == 'yy':
                return -2 * np.eye(5)

        elif keyf == 'G':
            if keyxy == 'x':
                J = np.zeros((13, 5))
                J[:5, :] = -np.eye(5)
                J[5:10, :] = np.eye(5)
                J[10, 0] = -1
                J[11, 0] = 1
                J[11, 1] = -np.exp(x[1])
                J[12, 1] = y[0]**2
                return J
            
            elif keyxy == 'y':
                J = np.zeros((13, 5))
                J[10, 0] = y[1]
                J[10, 1] = y[0]
                J[11, 2] = 1
                J[12, 0] = 2 * x[1] * y[0]
                return J
            
            elif keyxy == 'xx':
                H = np.zeros((65, 5))
                H[56, 1] = -np.exp(x[1])  # (row 57, col 2)
                return H
            
            elif keyxy == 'xy':
                H = np.zeros((65, 5))
                H[60, 1] = 2 * y[0]  # (row 61, col 2)
                return H
            
            elif keyxy == 'yy':
                H = np.zeros((65, 5))
                H[50, 1] = 1     # d^2G10/dy1dy2
                H[51, 0] = 1     # d^2G10/dy2dy1
                H[60, 0] = 2 * x[1]  # d^2G13/dy1dy1
                return H

        elif keyf == 'f':
            if keyxy == 'x':
                F = np.zeros(5)
                F[0] = y[1]**2
                F[1] = y[1]**2
                F[2] = (y[3]**2 + y[4]**2) * x[3] * x[4]
                F[3] = (y[3]**2 + y[4]**2) * x[2] * x[4]
                F[4] = (y[3]**2 + y[4]**2) * x[2] * x[3]
                return F
            
            elif keyxy == 'y':
                return np.array([
                    3 * y[0]**2,
                    2 * (x[0] + x[1]) * y[1],
                    0.1,
                    2 * y[3] * x[2] * x[3] * x[4],
                    2 * y[4] * x[2] * x[3] * x[4]
                ])
            
            elif keyxy == 'xx':
                H = np.zeros((5, 5))
                H[2, 3] = (y[3]**2 + y[4]**2) * x[4]
                H[2, 4] = (y[3]**2 + y[4]**2) * x[3]
                H[3, 2] = (y[3]**2 + y[4]**2) * x[4]
                H[3, 4] = (y[3]**2 + y[4]**2) * x[2]
                H[4, 2] = (y[3]**2 + y[4]**2) * x[3]
                H[4, 3] = (y[3]**2 + y[4]**2) * x[2]
                return H

            elif keyxy == 'xy':
                H = np.zeros((5, 5))
                H[0, 1] = 2 * y[1]
                H[1, 1] = 2 * y[1]
                H[3, 2] = 2 * y[3] * x[3] * x[4]
                H[3, 3] = 2 * y[3] * x[2] * x[4]
                H[3, 4] = 2 * y[3] * x[2] * x[3]
                H[4, 2] = 2 * y[4] * x[3] * x[4]
                H[4, 3] = 2 * y[4] * x[2] * x[4]
                H[4, 4] = 2 * y[4] * x[2] * x[3]
                return H

            elif keyxy == 'yy':
                return np.diag([
                    6 * y[0],
                    2 * (x[0] + x[1]),
                    0,
                    2 * x[2] * x[3] * x[4],
                    2 * x[2] * x[3] * x[4]
                ])

        elif keyf == 'g':
            if keyxy == 'x':
                J = np.zeros((13, 5))
                J[11, 0] = 1
                return J
            
            elif keyxy == 'y':
                J = np.zeros((13, 5))
                J[:5, :] = -np.eye(5)
                J[5:10, :] = np.eye(5)
                J[10, 0] = y[1]
                J[10, 1] = y[0]
                J[11, 2] = -2 * y[2]
                J[12, 2] = -np.exp(y[2])
                J[12, 3] = y[4]
                J[12, 4] = y[3]
                return J
            
            elif keyxy == 'xx':
                return np.zeros((65, 5))
            
            elif keyxy == 'xy':
                return np.zeros((65, 5))
            
            elif keyxy == 'yy':
                H = np.zeros((65, 5))
                H[50, 1] = 1
                H[51, 0] = 1
                H[55, 2] = -2
                H[60, 2] = -np.exp(y[2])
                H[61, 4] = 1
                H[62, 3] = 1
                return H
