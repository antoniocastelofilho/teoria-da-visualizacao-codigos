import numpy as np
from scipy.sparse.csgraph import shortest_path


def graph_stress(A, Y, steps=300):
    """Distances in number of edges, with weight 1/d^2, approximated in the plane
    by stress majorization (Chapter 18, now with weights)."""
    D = shortest_path(A, unweighted=True)
    W = 1 / (D + np.eye(len(D)))**2
    np.fill_diagonal(W, 0)
    M = np.linalg.pinv(np.diag(W.sum(1)) - W)
    for _ in range(steps):
        d = np.linalg.norm(Y[:, None] - Y, axis=-1)
        B = -W * np.divide(D, d, out=np.zeros_like(D), where=d > 0)
        np.fill_diagonal(B, -B.sum(1))
        Y = M @ B @ Y
    d = np.linalg.norm(Y[:, None] - Y, axis=-1)
    return Y, (W * (D - d)**2).sum() / 2
