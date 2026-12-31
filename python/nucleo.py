import numpy as np


def nucleo(x, t, h):
    """Densidade nos pontos t: média de normais de desvio h
    com centro em cada item."""
    u = (t[:, None] - x) / h
    f = np.exp(-u**2 / 2).mean(1)
    return f / (h * np.sqrt(2 * np.pi))
