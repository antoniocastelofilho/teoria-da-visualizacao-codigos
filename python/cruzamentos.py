import numpy as np


def cruzamentos(Y, E):
    """Pares de ligações que se cruzam. E tem uma ligação
    por linha; com um nó em comum, o par não conta."""
    def lado(a, b, c):
        (p, q), (r, s) = (b - a).T, (c - a).T
        return np.sign(p * s - q * r)
    total = 0
    for k, (i, j) in enumerate(E):
        a, b = Y[i], Y[j]
        c, d = Y[E[:k, 0]], Y[E[:k, 1]]
        X = lado(a, b, c) * lado(a, b, d) < 0
        X &= lado(c, d, a) * lado(c, d, b) < 0
        total += (X & ~np.isin(E[:k], (i, j)).any(1)).sum()
    return int(total)
