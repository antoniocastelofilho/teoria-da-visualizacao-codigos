import numpy as np


def observed_order(A):
    """Order, extrapolated value and estimated error of the
    last result, for steps h, h/2, h/4, ..."""
    A = np.asarray(A, float)
    d = np.diff(A)
    p = np.log2(np.abs(d[:-1] / d[1:]))
    correction = d[1:] / (2**p - 1)
    return p, A[2:] + correction, np.abs(correction)
