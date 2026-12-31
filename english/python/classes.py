import numpy as np


def classes(x, k):
    """Limits of the k classes with the least sum of squares
    within classes. Gives the largest item of each one."""
    x = np.sort(x)
    S, Q = (np.cumsum(np.r_[0, v]) for v in (x, x**2))
    n = len(x)
    D, cuts = np.r_[0, np.full(n, np.inf)], []
    for _ in range(k):
        j = np.arange(n + 1)
        i = j[:, None]
        m = np.maximum(j - i, 1)
        C = Q[j] - Q[i] - (S[j] - S[i])**2 / m
        C[i >= j] = np.inf
        T = D[:, None] + C
        cuts.append(T.argmin(0))
        D = T.min(0)
    end = [n]
    for c in cuts[:0:-1]:
        end.append(c[end[-1]])
    return x[np.array(end[::-1]) - 1]
