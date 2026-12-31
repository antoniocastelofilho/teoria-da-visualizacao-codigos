import numpy as np


def histogram(x, h, origin=0.0):
    """Density estimated by bins of width h, with an edge at
    the origin. Returns the edges and the heights."""
    a = np.floor((x.min() - origin) / h)
    b = np.floor((x.max() - origin) / h) + 1
    j = (np.floor((x - origin) / h) - a).astype(int)
    c = np.bincount(j, minlength=int(b - a))
    edges = origin + h * np.arange(a, b + 1)
    return edges, c / (len(x) * h)
