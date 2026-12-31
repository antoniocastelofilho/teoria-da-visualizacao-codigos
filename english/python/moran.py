import numpy as np


def moran(z, W):
    """Moran's index of z with neighborhoods W."""
    z = z - z.mean()
    return len(z) / W.sum() * (z @ W @ z) / (z @ z)


def moran_null(z, W, m, g):
    """The index after m random exchanges of places."""
    return np.array([moran(g.permutation(z), W)
                     for _ in range(m)])
