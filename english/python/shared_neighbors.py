import numpy as np
from scipy.spatial import cKDTree


def shared_neighbors(X, Y, k=10):
    """Fraction, per item, of the k nearest neighbors in X
    that remain among the k nearest in Y."""
    def nbrs(Z):
        q = cKDTree(Z).query(Z, k + 1)[1]
        # the item itself leaves, even if there are repeated points
        return [set([j for j in l if j != i][:k]) for i, l in enumerate(q)]
    return np.array([len(a & b) / k for a, b in zip(nbrs(X), nbrs(Y))])
