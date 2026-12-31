from itertools import permutations
import numpy as np


def marching_tetraedros(f, c):
    """Vértices e triângulos de f = c, na grade de passo 1."""
    P, T, num = [], [], {}

    def ponto(a, b):                       # a positivo, b negativo
        e = tuple(a + b)                   # o dobro do ponto médio
        if e not in num:
            num[e] = len(P)
            t = (c - f[tuple(b)]) / (f[tuple(a)] - f[tuple(b)])
            P.append(b + t * (a - b))
        return num[e]

    s = f > c
    S = sum(np.roll(s, (-i, -j, -k), (0, 1, 2)).astype(int)
            for i, j, k in np.ndindex(2, 2, 2))[:-1, :-1, :-1]
    for v in np.argwhere((S > 0) & (S < 8)):
        for ordem in permutations(np.eye(3, dtype=int)):
            q = v + np.cumsum([(0, 0, 0), *ordem], 0)
            mais = [x for x in q if s[tuple(x)]]
            menos = [x for x in q if not s[tuple(x)]]
            r = [ponto(a, b) for a in mais for b in menos]
            tri = [r[:3], r[1:]] if len(r) == 4 else [r] * (len(r) > 0)
            for t in tri:                  # orienta para os menores
                A, B, C = (P[i] for i in t)
                fora = np.mean(menos, 0) - np.mean(mais, 0)
                if np.cross(B - A, C - A) @ fora < 0:
                    t = t[::-1]
                T.append(t)
    return np.array(P), np.array(T)
