import numpy as np


def neighbors(n, m):
    """Neighbors in the n x m grid with each cell split into
    two triangles by the diagonal from (0, 0) to (1, 1)."""
    d = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    return [[(i + a) * m + j + b for a, b in d
             if 0 <= i + a < n and 0 <= j + b < m]
            for i, j in np.ndindex(n, m)]


def vertex_type(f, n, m):
    """1 - (Euler number of the lower link) inside: 1 at
    minima and maxima, 0 at regular ones, 1 - k at saddles."""
    d = [(1, 0), (1, 1), (0, 1), (-1, 0), (-1, -1), (0, -1)]
    f = np.asarray(f, float).reshape(n, m)
    order = np.empty(n * m, int)
    order[np.argsort(f, axis=None, kind="stable")] = np.arange(n * m)
    p = order.reshape(n, m)
    c = p[1:-1, 1:-1]
    b = np.stack([p[1 + i:n - 1 + i, 1 + j:m - 1 + j] < c for i, j in d])
    changes = (b != np.roll(b, 1, 0)).sum(0)
    return 1 - changes // 2
