import numpy as np


def poincare_index(V):
    """Poincare index of the interpolated field in each cell
    of the grid. V[i, j] is the vector at the vertex."""
    z = V[..., 0] + 1j * V[..., 1]
    ring = [z[:-1, :-1], z[1:, :-1], z[1:, 1:], z[:-1, 1:]]
    turn = sum(np.angle(b / a) for a, b in
               zip(ring, ring[1:] + ring[:1]))
    return np.rint(turn / (2 * np.pi)).astype(int)
