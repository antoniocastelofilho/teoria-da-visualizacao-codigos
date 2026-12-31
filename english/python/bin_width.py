import numpy as np


def bin_width(x):
    """Freedman-Diaconis rule."""
    q = np.quantile(x, [.25, .75])
    return 2 * (q[1] - q[0]) / len(x) ** (1 / 3)
