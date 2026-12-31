import numpy as np


def dependence(f, X, j, values):
    """Curves of f when column j takes each value, one per
    item. Their mean is the partial dependence."""
    C = np.empty((len(X), len(values)))
    for k, t in enumerate(values):
        Z = X.copy()
        Z[:, j] = t
        C[:, k] = f(Z)
    return C, C.mean(0)
