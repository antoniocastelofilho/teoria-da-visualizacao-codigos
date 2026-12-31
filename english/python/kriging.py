import numpy as np


def kriging(X, f, x, widths, noise=1e-3):
    """Prediction and standard deviation at the points x.
    Gaussian covariance of given widths, relative noise."""
    def K(a, b):
        d = (a[:, None] - b) / widths
        return np.exp(-(d**2).sum(-1) / 2)
    m, s = f.mean(), f.std()
    A = K(X, X) + noise**2 * np.eye(len(X))
    k = K(X, x)
    w = np.linalg.solve(A, k)
    var = 1 - (k * w).sum(0)
    return m + (f - m) @ w, s * np.sqrt(np.maximum(var, 0))
