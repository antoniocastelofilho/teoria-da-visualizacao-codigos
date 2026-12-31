import numpy as np


def autocorrelation(y, lags):
    """Correlation of the series with a shifted copy."""
    z = y - y.mean()
    return np.array([z[:len(z) - k] @ z[k:]
                     for k in range(lags + 1)]) / (z @ z)
