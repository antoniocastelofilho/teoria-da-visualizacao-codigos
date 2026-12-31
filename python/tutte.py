import numpy as np


def tutte(A, face):
    """Prende os nós da face em um polígono regular e põe
    cada um dos outros na média dos seus vizinhos."""
    n, m = len(A), len(face)
    t = 2 * np.pi * np.arange(m) / m
    M, B = np.diag(A.sum(1)) - A, np.zeros((n, 2))
    M[face] = np.eye(n)[face]
    B[face] = np.c_[np.cos(t), np.sin(t)]
    return np.linalg.solve(M, B)
