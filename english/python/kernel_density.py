import numpy as np


def kernel_density(x, t, h):
    """Density at the points t: mean of normals with standard
    deviation h, one centered at each item."""
    u = (t[:, None] - x) / h
    f = np.exp(-u**2 / 2).mean(1)
    return f / (h * np.sqrt(2 * np.pi))
