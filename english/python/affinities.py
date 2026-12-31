import numpy as np


def affinities(D, perplexity):
    """Probabilities p(j|i), by rows, with the same
    perplexity in all of them."""
    n, P = len(D), np.zeros_like(D)
    for i in range(n):
        o = np.arange(n) != i
        d = D[i, o]**2 - (D[i, o]**2).min()
        a, b = 0, 1 / d[d > 0].min()
        while entropy(d, b)[0] > np.log(perplexity):
            b *= 2
        for _ in range(60):
            m = (a + b) / 2
            h, p = entropy(d, m)
            a, b = (m, b) if h > np.log(perplexity) else (a, m)
        P[i, o] = p
    return P


def entropy(d, b):
    p = np.exp(-b * d)
    s = p.sum()
    return np.log(s) + b * (d @ p) / s, p / s
