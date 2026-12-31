import numpy as np


def posicoes(D, k):
    """Pontos em R^k a partir da matriz D de distâncias,
    e todos os autovalores, do maior para o menor."""
    n = len(D)
    J = np.eye(n) - 1 / n
    a, U = np.linalg.eigh(-J @ D**2 @ J / 2)
    a, U = a[::-1], U[:, ::-1]
    return U[:, :k] * np.sqrt(np.maximum(a[:k], 0)), a
