from itertools import permutations
import numpy as np


def marching_tetrahedra(f, c):
    """Vertices and triangles of f = c, on the grid of step 1."""
    P, T, num = [], [], {}

    def point(a, b):                       # a positive, b negative
        e = tuple(a + b)                   # twice the midpoint
        if e not in num:
            num[e] = len(P)
            t = (c - f[tuple(b)]) / (f[tuple(a)] - f[tuple(b)])
            P.append(b + t * (a - b))
        return num[e]

    s = f > c
    S = sum(np.roll(s, (-i, -j, -k), (0, 1, 2)).astype(int)
            for i, j, k in np.ndindex(2, 2, 2))[:-1, :-1, :-1]
    for v in np.argwhere((S > 0) & (S < 8)):
        for order in permutations(np.eye(3, dtype=int)):
            q = v + np.cumsum([(0, 0, 0), *order], 0)
            plus = [x for x in q if s[tuple(x)]]
            minus = [x for x in q if not s[tuple(x)]]
            r = [point(a, b) for a in plus for b in minus]
            tri = [r[:3], r[1:]] if len(r) == 4 else [r] * (len(r) > 0)
            for t in tri:                  # orients toward smaller values
                A, B, C = (P[i] for i in t)
                outward = np.mean(minus, 0) - np.mean(plus, 0)
                if np.cross(B - A, C - A) @ outward < 0:
                    t = t[::-1]
                T.append(t)
    return np.array(P), np.array(T)
