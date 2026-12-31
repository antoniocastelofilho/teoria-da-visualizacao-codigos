import numpy as np


def kmeans(X, C, steps=300):
    """Alternates the two minimizations until the centers C
    stop. Returns clusters, centers and the energy."""
    for _ in range(steps):
        D = ((X[:, None] - C)**2).sum(-1)
        r = D.argmin(1)
        N = np.array([X[r == k].mean(0) if (r == k).any()
                      else C[k] for k in range(len(C))])
        if np.allclose(N, C):
            break
        C = N
    return r, C, D.min(1).sum()
