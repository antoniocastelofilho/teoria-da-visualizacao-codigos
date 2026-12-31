import numpy as np


def velocity(x, t, data):
    """Field that carries the standard normal (t = 0) to the
    data (t = 1), at the points x, for 0 <= t < 1."""
    d2 = ((x[:, None] - t * data)**2).sum(-1)
    e = -d2 / (2 * (1 - t)**2)
    p = np.exp(e - e.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return (p @ data - x) / (1 - t)
