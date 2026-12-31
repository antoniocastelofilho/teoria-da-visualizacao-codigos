import numpy as np


def alinhamento(x, y):
    """Menor soma de |x_i - y_j| em um alinhamento."""
    D = np.full((len(x) + 1, len(y) + 1), np.inf)
    D[0, 0] = 0
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            antes = min(D[i, j], D[i, j + 1], D[i + 1, j])
            D[i + 1, j + 1] = abs(a - b) + antes
    return D[-1, -1]
