import numpy as np


def medidas_malha(P, T):
    """Característica de Euler, lados de bordo, área e volume."""
    L = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1)
    L, vezes = np.unique(L, axis=0, return_counts=True)
    A, B, C = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    n = np.cross(B - A, C - A)             # normal vezes 2 áreas
    chi = len(np.unique(T)) - len(L) + len(T)
    area = np.linalg.norm(n, axis=1).sum() / 2
    return chi, (vezes == 1).sum(), area, (A * n).sum() / 6
