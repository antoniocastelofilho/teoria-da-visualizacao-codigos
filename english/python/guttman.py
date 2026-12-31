import numpy as np


def guttman(D, Y):
    """One step of stress majorization: each point moves to
    the mean of the places the others indicate for it."""
    n = len(Y)
    d = np.linalg.norm(Y[:, None] - Y, axis=-1)
    R = np.divide(D, d, out=np.zeros((n, n)), where=d > 0)
    return (R.sum(1)[:, None] * Y - R @ Y) / n


def stress(D, Y):
    """Sum over the pairs of the squared errors."""
    d = np.linalg.norm(Y[:, None] - Y, axis=-1)
    return ((D - d)**2).sum() / 2
