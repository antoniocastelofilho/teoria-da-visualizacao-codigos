import numpy as np


def occupancy(points, shape):
    """Counts the points of [0, 1)^2 in each pixel. Returns
    the count and the fraction of points left hidden."""
    i, j = (points * shape).astype(int).T
    n = np.zeros(shape, int)
    np.add.at(n, (i, j), 1)
    return n, 1 - (n > 0).sum() / len(points)
