import numpy as np


def classes(x, k):
    """Limites das k classes de menor soma de quadrados
    dentro das classes. Dá o maior item de cada uma."""
    x = np.sort(x)
    S, Q = (np.cumsum(np.r_[0, v]) for v in (x, x**2))
    n = len(x)
    D, corte = np.r_[0, np.full(n, np.inf)], []
    for _ in range(k):
        j = np.arange(n + 1)
        i = j[:, None]
        m = np.maximum(j - i, 1)
        C = Q[j] - Q[i] - (S[j] - S[i])**2 / m
        C[i >= j] = np.inf
        T = D[:, None] + C
        corte.append(T.argmin(0))
        D = T.min(0)
    fim = [n]
    for c in corte[:0:-1]:
        fim.append(c[fim[-1]])
    return x[np.array(fim[::-1]) - 1]
