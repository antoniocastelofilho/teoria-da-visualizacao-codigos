import numpy as np


def cubo(cx, cy, b):
    """Contagens acumuladas: S[i, j] é o número de itens
    com classe de x menor que i e de y menor que j."""
    H = np.bincount(cx * b + cy, minlength=b * b)
    S = np.zeros((b + 1, b + 1), int)
    S[1:, 1:] = H.reshape(b, b).cumsum(0).cumsum(1)
    return S


def escova(S, j, k):
    """Histograma de x entre os itens com j <= y < k."""
    return np.diff(S[:, k] - S[:, j])
