import numpy as np


def components(X, k):
    """Coordinates, directions and variances of the first k
    principal components. The rows of X are the items."""
    X = X - X.mean(0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:k].T, Vt[:k].T, s**2 / (len(X) - 1)
