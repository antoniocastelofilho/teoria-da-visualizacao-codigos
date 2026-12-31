import numpy as np


def roc(s, y):
    """False and true positive rates for each threshold,
    from the highest to the lowest."""
    o = np.argsort(-s, kind="stable")
    s, y = s[o], y[o]
    last = np.append(np.diff(s) != 0, True)
    f, v = np.cumsum(1 - y)[last], np.cumsum(y)[last]
    return np.r_[0, f / f[-1]], np.r_[0, v / v[-1]]
