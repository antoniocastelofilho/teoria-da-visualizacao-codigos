import numpy as np


def kmedias(X, C, passos=300):
    """Alterna as duas minimizações até os centros C
    pararem. Devolve grupos, centros e a energia."""
    for _ in range(passos):
        D = ((X[:, None] - C)**2).sum(-1)
        r = D.argmin(1)
        N = np.array([X[r == k].mean(0) if (r == k).any()
                      else C[k] for k in range(len(C))])
        if np.allclose(N, C):
            break
        C = N
    return r, C, D.min(1).sum()
