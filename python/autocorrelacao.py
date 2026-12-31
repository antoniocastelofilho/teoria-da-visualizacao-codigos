import numpy as np


def autocorrelacao(y, atrasos):
    """Correlação da série com ela mesma, deslocada."""
    z = y - y.mean()
    return np.array([z[:len(z) - k] @ z[k:]
                     for k in range(atrasos + 1)]) / (z @ z)
