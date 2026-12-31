import numpy as np


def largura(x):
    """Regra de Freedman e Diaconis."""
    q = np.quantile(x, [.25, .75])
    return 2 * (q[1] - q[0]) / len(x) ** (1 / 3)
