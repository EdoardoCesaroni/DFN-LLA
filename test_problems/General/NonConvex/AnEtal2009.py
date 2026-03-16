import numpy as np

def AnEtal2009(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all functions defining the AnEtal2009 problem 
    and their first and second order derivatives.

    [dim_x, dim_y, dim_G, dim_g] = [2, 2, 6, 4]
    """

    if keyf == 'dim':
        dim_x, dim_y, dim_G, dim_g = [2,2,6,4]
        return dim_x, dim_y, dim_G, dim_g 

    
    def data():
        """Returns problem-specific matrices and vectors."""
        
        # A=[0 35/9;-2 79/9]
        # B=[44/9 67/9; -46/9 8/9]
        # d=[-61.57778; -0.8]
        # P=[-17.85 6.575; 30.325 30.325]
        # Q=[21.10204,11.81633;11.81633,-14.44898]
        # q=[-18.21053;13.05263]
        # D=[5  67/9; -25/3 3.00000          
        #   -26/3 -77/9;  58/9 -46/9]
        # E=[35/9  16/9; 62/9 55/9
        #   -48/9 -7; 13/9 40/9]
        # b=[-39.62222;-60.00000;72.37778;-17.28889]


        H = np.array([[-3.8,  4.4,  1.2, -2.2],  
                      [ 4.4, -2.2,  0.6,  1.8],
                      [ 1.2,  0.6,  0.0,  0.4], 
                      [-2.2,  1.8,  0.4,  0.0]])
        c = np.array([935.74474, 87.53654, 121.96196, 299.24825])
        A = np.array([[ 0.00000,  3.88889], 
                      [-2.00000,  8.77778]])
        B = np.array([[ 4.88889,  7.44444], 
                      [-5.11111,  0.88889]])
        d = np.array([-61.57778, -0.80000])
        P = np.array([[-17.85000,  6.57500], 
                      [ 30.32500, 30.32500]])
        Q = np.array([[ 21.10204, 11.81633], 
                      [ 11.81633, -14.44898]])
        q = np.array([-18.21053, 13.05263])
        D = np.array([[ 5.00000,  7.44444], 
                      [-8.33333,  3.00000],
                      [-8.66667, -8.55556],  
                      [ 6.44444, -5.11111]])
        E = np.array([[ 3.88889,  1.77778], 
                      [ 6.88889,  6.11111],
                      [-5.33333, -7.00000],  
                      [ 1.44444,  4.44444]])
        b = np.array([-39.62222, -60.00000, 72.37778, -17.28889])
        return H, c, A, B, d, P, Q, q, D, E, b

    H, c, A, B, d, P, Q, q, D, E, b = data()

    if keyxy is None:
        if keyf == 'F':
            return x.T @ H[:2, :2] @ x / 2 + x.T @ H[:2, 2:] @ y / 2 +  y.T @ H[2:, :2] @ x / 2 + y.T @ H[2:, 2:] @ y / 2 + x.T @ c[:2] + y.T @ c[2:]
        elif keyf == 'G':
            if keyG == None:
                return np.array([
                    [-x[0]],                  
                    [-x[1]],                  
                    [-y[0]],                  
                    [-y[1]],                  
                    [A[0, 0]*x[0] + A[0, 1]*x[1] + B[0, 0]*y[0] + B[0, 1]*y[1] + d[0]],  
                    [A[1, 0]*x[0] + A[1, 1]*x[1] + B[1, 0]*y[0] + B[1, 1]*y[1] + d[1]]   
                    ]).reshape(-1,1)
            elif keyG == 'general':
                return np.array([              
                    [-y[0]],                  
                    [-y[1]],                  
                    [A[0, 0]*x[0] + A[0, 1]*x[1] + B[0, 0]*y[0] + B[0, 1]*y[1] + d[0]],  
                    [A[1, 0]*x[0] + A[1, 1]*x[1] + B[1, 0]*y[0] + B[1, 1]*y[1] + d[1]]   
                    ]).reshape(-1,1)
            elif keyG == 'box':
                return np.array([
                    [0,np.inf],                  
                    [0,np.inf],                  
                    ])
        elif keyf == 'f':
            return y.T @ (P @ x + q) + y.T @ Q @ y / 2
        elif keyf == 'g':
            return np.array([
                [D[0, 0]*x[0] + D[0, 1]*x[1] + E[0, 0]*y[0] + E[0, 1]*y[1] + b[0]],  
                [D[1, 0]*x[0] + D[1, 1]*x[1] + E[1, 0]*y[0] + E[1, 1]*y[1] + b[1]],  
                [D[2, 0]*x[0] + D[2, 1]*x[1] + E[2, 0]*y[0] + E[2, 1]*y[1] + b[2]],  
                [D[3, 0]*x[0] + D[3, 1]*x[1] + E[3, 0]*y[0] + E[3, 1]*y[1] + b[3]]   
            ])
    else:
        if keyf == 'F':
            z = H @ np.concatenate([x, y]) + c
            if keyxy == 'x':
                return z[:2]
            elif keyxy == 'y':
                return z[2:]
            elif keyxy == 'xx':
                return H[:2, :2]
            elif keyxy == 'xy':
                return H[2:, :2]
            elif keyxy == 'yy':
                return H[2:, 2:]

        elif keyf == 'G':
            if keyxy == 'x':
                return np.vstack([-np.eye(2), np.zeros((2, 2)), A])
            elif keyxy == 'y':
                return np.vstack([np.zeros((2, 2)), -np.eye(2), B])
            elif keyxy in {'xx', 'xy', 'yy'}:
                return np.zeros((12, 2))

        elif keyf == 'f':
            if keyxy == 'x':
                return P.T @ y
            elif keyxy == 'y':
                return P @ x + q + (Q + Q.T) @ y / 2
            elif keyxy == 'xx':
                return np.zeros((2, 2))
            elif keyxy == 'xy':
                return P
            elif keyxy == 'yy':
                return (Q + Q.T) / 2

        elif keyf == 'g':
            if keyxy == 'x':
                return D
            elif keyxy == 'y':
                return E
            elif keyxy in {'xx', 'xy', 'yy'}:
                return np.zeros((8, 2))

    return None
