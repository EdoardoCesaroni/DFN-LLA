import numpy as np

def SinhaMaloDeb2014TP10(x: np.ndarray, y: np.ndarray, keyf: str, keyxy: str = None):
    """
    This function provides all functions defining the SinhaMaloDeb2014TP10 problem
    and their first and second-order derivatives.
    [dim_x, dim_y, dim_G, dim_g] = [10, 10, 0, 20]
    """
    if keyf == 'dim':
        return np.array([10, 10, 0, 20])
    
    if keyxy is None:
        if keyf == 'F':
            return np.sum((x - 1)**2 + y**2)
        elif keyf == 'G':
            return np.hstack((np.ones((len(x),1))*(-np.inf),np.ones((len(x),1))*(np.inf)))
        elif keyf == 'f':
            t = np.sqrt(np.arange(1, 11)).reshape(-1, 1)
            xy = x * y
            return np.exp(1 + np.sum(xy**2) / 4000 - np.prod(np.cos(xy / t)))
        elif keyf == 'g':
            return np.vstack((y.reshape(-1,1) - np.pi, -y.reshape(-1,1) - np.pi))
    else:
        if keyf == 'F':
            if keyxy == 'x':
                return 2 * (x - 1)
            elif keyxy == 'y':
                return 2 * y
            elif keyxy == 'xx':
                return 2 * np.eye(10)
            elif keyxy == 'xy':
                return np.zeros((10, 10))
            elif keyxy == 'yy':
                return 2 * np.eye(10)
        elif keyf == 'G':
            return np.array([])  # Empty array for all cases
        elif keyf == 'f':
            t = np.sqrt(np.arange(1, 11)).reshape(-1, 1)
            xy = x * y
            yt = y / t
            xt = x / t
            xyt = xy / t
            p = np.sum(xy**2) / 2
            q = -np.prod(np.cos(xyt))
            f0 = np.exp(1 + p / 2000 + q)
            px = xy * y
            py = xy * x
            qx = -q * yt * np.tan(xyt)
            qy = -q * xt * np.tan(xyt)
            if keyxy == 'x':
                return f0 * (px / 2000 + qx)
            elif keyxy == 'y':
                return f0 * (py / 2000 + qy)
            elif keyxy == 'xx':
                pq = px / 2000 + qx
                yt2 = yt * np.tan(xyt)
                qxx = q * (yt2 @ yt2.T - np.diag((yt * (1 / np.cos(xyt))**2).flatten()))
                return f0 * (pq @ pq.T + np.diag(y.flatten()**2 / 2000) + qxx)
            elif keyxy == 'xy':
                pqx = px / 2000 + qx
                pqy = py / 2000 + qy
                xt2 = xt * np.tan(xyt)
                yt2 = yt * np.tan(xyt)
                qxy = q * (xt2 @ yt2.T - np.diag((np.tan(xyt) / t + xt * yt * (1 / np.cos(xyt))**2).flatten()))
                return f0 * (pqy @ pqx.T + np.diag(xy.flatten() / 1000) + qxy)
            elif keyxy == 'yy':
                pq = py / 2000 + qy
                xt2 = xt * np.tan(xyt)
                qyy = q * (xt2 @ xt2.T - np.diag((xt * (1 / np.cos(xyt))**2).flatten()))
                return f0 * (pq @ pq.T + np.diag(x.flatten()**2 / 2000) + qyy)
        elif keyf == 'g':
            if keyxy == 'x':
                return np.zeros((20, 10))
            elif keyxy == 'y':
                return np.vstack((np.eye(10), -np.eye(10)))
            elif keyxy == 'xx':
                return np.zeros((200, 10))
            elif keyxy == 'xy':
                return np.zeros((200, 10))
            elif keyxy == 'yy':
                return np.zeros((200, 10))



