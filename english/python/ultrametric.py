import numpy as np


def ultrametric(D):
    """Height at which each pair merges in single linkage:
    the smallest possible largest step of a path."""
    U = D.copy()
    for k in range(len(U)):
        U = np.minimum(U, np.maximum(U[:, k, None], U[k]))
    return U
