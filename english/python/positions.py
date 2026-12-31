import numpy as np


def positions(D, k):
    """Points in R^k from the matrix D of distances, and all
    the eigenvalues, from largest to smallest."""
    n = len(D)
    J = np.eye(n) - 1 / n
    a, U = np.linalg.eigh(-J @ D**2 @ J / 2)
    a, U = a[::-1], U[:, ::-1]
    return U[:, :k] * np.sqrt(np.maximum(a[:k], 0)), a
