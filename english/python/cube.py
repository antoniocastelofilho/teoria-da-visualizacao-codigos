import numpy as np


def cube(cx, cy, b):
    """Cumulative counts: S[i, j] is the number of items
    with x bin below i and y bin below j."""
    H = np.bincount(cx * b + cy, minlength=b * b)
    S = np.zeros((b + 1, b + 1), int)
    S[1:, 1:] = H.reshape(b, b).cumsum(0).cumsum(1)
    return S


def brush(S, j, k):
    """Histogram of x over the items with j <= y < k."""
    return np.diff(S[:, k] - S[:, j])
