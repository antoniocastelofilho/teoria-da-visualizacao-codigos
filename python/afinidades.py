import numpy as np


def afinidades(D, perplexidade):
    """Probabilidades p(j|i), nas linhas, com a mesma
    perplexidade em todas."""
    n, P = len(D), np.zeros_like(D)
    for i in range(n):
        o = np.arange(n) != i
        d = D[i, o]**2 - (D[i, o]**2).min()
        a, b = 0, 1 / d[d > 0].min()
        while entropia(d, b)[0] > np.log(perplexidade):
            b *= 2
        for _ in range(60):
            m = (a + b) / 2
            h, p = entropia(d, m)
            a, b = (m, b) if h > np.log(perplexidade) else (a, m)
        P[i, o] = p
    return P


def entropia(d, b):
    p = np.exp(-b * d)
    s = p.sum()
    return np.log(s) + b * (d @ p) / s, p / s
