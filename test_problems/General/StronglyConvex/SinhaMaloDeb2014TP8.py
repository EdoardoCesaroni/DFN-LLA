import numpy as np

def SinhaMaloDeb2014TP8(x: np.ndarray, y: np.ndarray, keyf: str, keyG: str=None, keyxy: str = None):
    """
    This function provides all components defining the SinhaMaloDeb2014TP8 problem
    and their first and second order derivatives.
    [dim_x dim_y dim_G dim_g] = [2 2 5 6]
    """
    if keyf == 'dim':
        return [2, 2, 5, 6]

    if keyxy is None:
        if keyf == 'F':
            # scalar
            return (np.dot(np.array([2, 2]), x) + np.dot(np.array([-3, -3]), y) - 60) ** 2
        elif keyf == 'G':
            if keyG == None:
                G = []
                G.append(np.array([-x[0]]))     
                G.append(np.array([-x[1]]))     
                G.append(np.array([x[0]-50]))     
                G.append(np.array([x[1]-50]))    
                G.append(np.array([x[0] + x[1] + y[0] - 2*y[1] - 40])) 
                return np.vstack(G)
            
            elif keyG == 'general':
                G = []
                G.append(np.array([x[0] + x[1] + y[0] - 2*y[1] - 40])) 
                return np.vstack(G)

            elif keyG == 'box':
                return np.array([[0,50],[0,50]])
            
        elif keyf == 'f':
            # scalar
            return np.sum((y - x + 20) ** 2)
        elif keyf == 'g':
            # vector of shape (6, 1)
            g = []
            g.append(np.array([2*y[0] - x[0] + 10]))  
            g.append(np.array([2*y[1] - x[1] + 10]))  
            g.append(np.array([y[0] - 20]))    
            g.append(np.array([y[1] - 20]))    
            g.append(np.array([-y[0] - 10]))    
            g.append(np.array([-y[1] - 10]))        
            return np.vstack(g)
    else:
        if keyf == 'F':
            z = np.dot(np.array([2, 2]), x) + np.dot(np.array([-3, -3]), y) - 60
            if keyxy == 'x':
                return np.array([[4 * z], [4 * z]])  # shape (2, 1)
            elif keyxy == 'y':
                return np.array([[-6 * z], [-6 * z]])  # shape (2, 1)
            elif keyxy == 'xx':
                return 8 * np.ones((2, 2))
            elif keyxy == 'xy':
                return -12 * np.ones((2, 2))
            elif keyxy == 'yy':
                return 18 * np.ones((2, 2))
        elif keyf == 'G':
            if keyxy == 'x':
                return np.array([
                    [-1,  0],
                    [ 0, -1],
                    [ 1,  0],
                    [ 0,  1],
                    [ 1,  1]
                ])
            elif keyxy == 'y':
                return np.zeros((5, 2))
                w[4, :] = [1, -2]
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((10, 2))
        elif keyf == 'f':
            if keyxy == 'x':
                return -2 * (y - x + 20)
            elif keyxy == 'y':
                return 2 * (y - x + 20)
            elif keyxy == 'xx':
                return 2 * np.eye(2)
            elif keyxy == 'xy':
                return -2 * np.eye(2)
            elif keyxy == 'yy':
                return 2 * np.eye(2)
        elif keyf == 'g':
            if keyxy == 'x':
                return np.vstack([
                    -np.eye(2),
                    np.zeros((4, 2))
                ])
            elif keyxy == 'y':
                return np.vstack([
                    2 * np.eye(2),
                    np.eye(2),
                    -np.eye(2)
                ])
            elif keyxy in ['xx', 'xy', 'yy']:
                return np.zeros((12, 2))

