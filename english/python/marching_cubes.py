import numpy as np
from loops import CORNERS, FACES, loops


def fan(cycle):
    """Triangulates the cycle, no diagonals on cube faces."""
    n = len(cycle)
    for r in range(n):
        q = cycle[r:] + cycle[:r]
        if not any({*q[0], *q[k]} <= set(F)
                   for k in range(2, n - 1) for F in FACES):
            return [(q[0], q[k], q[k + 1])
                    for k in range(1, n - 1)]


TABLE = [[t for q in loops(k) for t in fan(q)]
         for k in range(256)]


def marching_cubes(f, c, cells=None):
    """Vertices and triangles of f = c, with step 1."""
    if cells is None:
        n = [k - 1 for k in f.shape]
        cells = np.argwhere(np.ones(n))
    F = np.stack([f[tuple((cells + q).T)]
                  for q in CORNERS], 1)
    cases = ((F > c) << np.arange(8)).sum(1)
    P, T, num = [], [], {}
# book
    for v, g, k in zip(cells, F, cases):
        for tri in TABLE[k]:
            for a, b in tri:
                e = tuple(2 * v + CORNERS[a] + CORNERS[b])
                if e not in num:
                    num[e] = len(P)
                    t = (c - g[a]) / (g[b] - g[a])
                    p = (CORNERS[a]
                         + t * (CORNERS[b] - CORNERS[a]))
                    P.append(v + p)
                T.append(num[e])
# end
    return np.array(P), np.array(T).reshape(-1, 3)
