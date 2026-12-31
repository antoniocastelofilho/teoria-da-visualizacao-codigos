import numpy as np


def bradley(V, passos=2000):
    """Notas de Bradley e Terry. V[i, j] é o número de vezes
    que i foi preferido a j."""
    N, p = V + V.T, np.ones(len(V))
    for _ in range(passos):
        p = V.sum(1) / (N / (p[:, None] + p)).sum(1)
        p /= np.exp(np.log(p).mean())
    return np.log(p)
