import numpy as np


def multilinear(f, x):
    """Interpolates f, of any dimension, at the points x
    (one per row), in units of the grid step."""
    i = np.clip(x.astype(int), 0, np.array(f.shape) - 2)
    t = x - i                    # position in the cell
    total = 0
    for corner in np.ndindex((2,) * f.ndim):
        c = np.array(corner)
        weight = np.where(c, t, 1 - t).prod(1)
        total = total + weight * f[tuple((i + c).T)]
    return total
