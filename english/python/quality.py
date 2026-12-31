import numpy as np


def quality(D, E, k=10):
    """Neighbors kept, trustworthiness and continuity, per
    item. D: distances in the data; E: in the figure."""
    n = len(D)
    r = np.argsort(np.argsort(D, 1), 1)
    s = np.argsort(np.argsort(E, 1), 1)
    a, b = (r > 0) & (r <= k), (s > 0) & (s <= k)
    c = 2 / (k * (2 * n - 3 * k - 1))
    false_ones = np.where(b & ~a, r - k, 0).sum(1)
    lost = np.where(a & ~b, s - k, 0).sum(1)
    return ((a & b).sum(1) / k,
            1 - c * false_ones, 1 - c * lost)
