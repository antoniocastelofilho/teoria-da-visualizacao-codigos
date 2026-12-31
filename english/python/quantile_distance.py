import numpy as np


def quantile_distance(x, y):
    """Area between the cumulative curves of x and y."""
    t = np.sort(np.concatenate([x, y]))
    F, G = (np.searchsorted(np.sort(z), t[:-1], "right")
            / len(z) for z in (x, y))
    return (abs(F - G) * np.diff(t)).sum()
