import numpy as np


def tutte(A, face):
    """Pins the nodes of the face to a regular polygon and
    puts each of the others at the mean of its neighbors."""
    n, m = len(A), len(face)
    t = 2 * np.pi * np.arange(m) / m
    M, B = np.diag(A.sum(1)) - A, np.zeros((n, 2))
    M[face] = np.eye(n)[face]
    B[face] = np.c_[np.cos(t), np.sin(t)]
    return np.linalg.solve(M, B)
