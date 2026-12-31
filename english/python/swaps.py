import numpy as np


def swaps(x, y):
    """Pairs of items whose lines cross between two parallel
    axes: the order in x is the reverse of that in y."""
    a = np.sign(x[:, None] - x) * np.sign(y[:, None] - y)
    return int((a < 0).sum()) // 2
