import numpy as np


def vizinhos(n, m):
    """Vizinhos na grade n x m com cada célula dividida em
    dois triângulos pela diagonal de (0, 0) a (1, 1)."""
    d = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    return [[(i + a) * m + j + b for a, b in d
             if 0 <= i + a < n and 0 <= j + b < m]
            for i, j in np.ndindex(n, m)]


def tipo(f, n, m):
    """1 - (Euler do elo inferior) nos vértices internos: 1 em
    mínimos e máximos, 0 em regulares, 1 - k em selas."""
    d = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    f = np.asarray(f, float).reshape(n, m)
    ordem = np.empty(n * m, int)
    ordem[np.argsort(f, axis=None, kind="stable")] = np.arange(n * m)
    p = ordem.reshape(n, m)
    c = p[1:-1, 1:-1]
    b = np.stack([p[1 + i:n - 1 + i, 1 + j:m - 1 + j] < c for i, j in d])
    trocas = (b != np.roll(b, 1, 0)).sum(0)
    return 1 - trocas // 2
