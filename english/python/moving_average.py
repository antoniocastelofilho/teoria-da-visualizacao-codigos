import numpy as np


def moving_average(y, k):
    """Moving average with k neighbors on each side, except
    at the ends, where the window is cut."""
    S = np.r_[0, np.cumsum(y)]
    i = np.arange(len(y))
    a = np.maximum(i - k, 0)
    b = np.minimum(i + k + 1, len(y))
    return (S[b] - S[a]) / (b - a)
