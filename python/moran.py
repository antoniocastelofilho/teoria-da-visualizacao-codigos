import numpy as np


def moran(z, W):
    """Índice de Moran de z com vizinhanças W."""
    z = z - z.mean()
    return len(z) / W.sum() * (z @ W @ z) / (z @ z)


def acaso_moran(z, W, m, g):
    """O índice depois de m trocas de lugar ao acaso."""
    return np.array([moran(g.permutation(z), W)
                     for _ in range(m)])
