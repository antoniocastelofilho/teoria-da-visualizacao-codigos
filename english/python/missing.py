import numpy as np


def missing(x, y, groups=10):
    """Mean of y with missing items (nan): from the ones that
    remain, and corrected by groups of the column x."""
    observed = ~np.isnan(y)
    q = np.quantile(x, np.linspace(0, 1, groups + 1)[1:-1])
    k = np.searchsorted(q, x)
    n = np.bincount(k, minlength=groups)
    m = np.bincount(k[observed], y[observed], groups)
    m = m / np.bincount(k[observed], minlength=groups)
    return y[observed].mean(), (n * m).sum() / len(x)
