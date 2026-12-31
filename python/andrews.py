import numpy as np


def andrews(X, t):
    """Uma curva por linha de X, nos instantes t."""
    k = np.arange(X.shape[1])
    m = (k + 1) // 2
    B = np.where(k % 2, np.sin(np.outer(t, m)),
                 np.cos(np.outer(t, m)))
    B[:, 0] = np.sqrt(.5)
    return X @ B.T
