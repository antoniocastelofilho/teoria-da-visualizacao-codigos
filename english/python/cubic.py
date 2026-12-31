import numpy as np


def cubic(f, x):
    """Catmull-Rom interpolation at the points x, in units
    of the step, one cell or more from the border."""
    i = np.clip(x.astype(int), 1, np.array(f.shape) - 3)
    t = x - i
    w = [(-t + 2*t**2 - t**3) / 2, (2 - 5*t**2 + 3*t**3) / 2,
         (t + 4*t**2 - 3*t**3) / 2, (t**3 - t**2) / 2]
    total = 0
    for c in np.ndindex((4,) * f.ndim):
        weight = np.prod([w[c[e]][:, e] for e in range(f.ndim)], 0)
        total = total + weight * f[tuple((i + np.array(c) - 1).T)]
    return total
