import numpy as np
from critical_points import critical_points


def deviator(D):
    """Vector of the deviator of symmetric 2x2 matrices."""
    a, c = D[..., 0, 0], D[..., 1, 1]
    return np.stack([(a - c) / 2, D[..., 0, 1]], -1)


def degenerate_points(D):
    """Points where the eigenvalues coincide and the index
    of the direction field at each one: 1/2 or -1/2."""
    P, J = critical_points(deviator(D))
    return P, np.sign(np.linalg.det(J)) / 2


def direction(D):
    """Angle of the eigenvector of the top eigenvalue."""
    d = deviator(D)
    return np.arctan2(d[..., 1], d[..., 0]) / 2
