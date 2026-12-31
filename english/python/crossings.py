import numpy as np


def crossings(Y, E):
    """Pairs of edges that cross. E has one edge per row;
    pairs that share a node do not count."""
    def side(a, b, c):
        (p, q), (r, s) = (b - a).T, (c - a).T
        return np.sign(p * s - q * r)
    total = 0
    for k, (i, j) in enumerate(E):
        a, b = Y[i], Y[j]
        c, d = Y[E[:k, 0]], Y[E[:k, 1]]
        X = side(a, b, c) * side(a, b, d) < 0
        X &= side(c, d, a) * side(c, d, b) < 0
        total += (X & ~np.isin(E[:k], (i, j)).any(1)).sum()
    return int(total)
