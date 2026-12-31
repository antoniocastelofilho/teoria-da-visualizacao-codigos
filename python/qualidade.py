import numpy as np


def qualidade(D, E, k=10):
    """Vizinhos conservados, confiabilidade e continuidade,
    por item. D: distâncias nos dados; E: na figura."""
    n = len(D)
    r = np.argsort(np.argsort(D, 1), 1)
    s = np.argsort(np.argsort(E, 1), 1)
    a, b = (r > 0) & (r <= k), (s > 0) & (s <= k)
    c = 2 / (k * (2 * n - 3 * k - 1))
    falsos = np.where(b & ~a, r - k, 0).sum(1)
    perdidos = np.where(a & ~b, s - k, 0).sum(1)
    return ((a & b).sum(1) / k,
            1 - c * falsos, 1 - c * perdidos)
