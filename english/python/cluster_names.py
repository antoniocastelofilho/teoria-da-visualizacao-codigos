import numpy as np


def cluster_names(N, r, how_many=3):
    """Most typical columns of each cluster. N[i, j] counts
    word j in text i, and r[i] is the cluster of text i."""
    G = np.array([N[r == g].sum(0) for g in np.unique(r)])
    p = G / G.sum(1, keepdims=True)
    rarity = np.log(len(G) / (G > 0).sum(0).clip(1))
    return np.argsort(-p * rarity, 1)[:, :how_many]
