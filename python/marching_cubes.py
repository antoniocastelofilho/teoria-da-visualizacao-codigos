import numpy as np
from lacos import CANTO, FACES, lacos


def leque(ciclo):
    """Triangula o ciclo sem diagonais nas faces do cubo."""
    n = len(ciclo)
    for r in range(n):
        q = ciclo[r:] + ciclo[:r]
        if not any({*q[0], *q[k]} <= set(F)
                   for k in range(2, n - 1) for F in FACES):
            return [(q[0], q[k], q[k + 1])
                    for k in range(1, n - 1)]


TABELA = [[t for q in lacos(k) for t in leque(q)]
          for k in range(256)]


def marching_cubes(f, c, celulas=None):
    """Vértices e triângulos de f = c, com passo 1."""
    if celulas is None:
        n = [k - 1 for k in f.shape]
        celulas = np.argwhere(np.ones(n))
    F = np.stack([f[tuple((celulas + q).T)]
                  for q in CANTO], 1)
    casos = ((F > c) << np.arange(8)).sum(1)
    P, T, num = [], [], {}
# livro
    for v, g, k in zip(celulas, F, casos):
        for tri in TABELA[k]:
            for a, b in tri:
                e = tuple(2 * v + CANTO[a] + CANTO[b])
                if e not in num:
                    num[e] = len(P)
                    t = (c - g[a]) / (g[b] - g[a])
                    p = CANTO[a] + t * (CANTO[b] - CANTO[a])
                    P.append(v + p)
                T.append(num[e])
# fim
    return np.array(P), np.array(T).reshape(-1, 3)
