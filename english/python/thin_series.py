import numpy as np


def thin_series(t, y, w):
    """Items that are enough to draw in w columns: first,
    last, minimum and maximum of each one."""
    c = ((t - t[0]) / (t[-1] - t[0]) * w).astype(int)
    c = np.minimum(c, w - 1)
    keep = set()
    for j in np.unique(c):
        i = np.flatnonzero(c == j)
        v = y[i]
        keep |= {i[0], i[-1], i[v.argmin()], i[v.argmax()]}
    return np.array(sorted(keep))
