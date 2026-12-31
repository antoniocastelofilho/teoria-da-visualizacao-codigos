import numpy as np


def bradley(V, steps=2000):
    """Bradley-Terry scores. V[i, j] is the number of times
    that i was preferred to j."""
    N, p = V + V.T, np.ones(len(V))
    for _ in range(steps):
        p = V.sum(1) / (N / (p[:, None] + p)).sum(1)
        p /= np.exp(np.log(p).mean())
    return np.log(p)
