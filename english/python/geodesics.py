import numpy as np
from scipy.sparse.csgraph import shortest_path
# distances along the data
def geodesics(D, k):
    """Shortest paths in the graph that links each item to
    its k nearest neighbors. Infinite if disconnected."""
    G = np.zeros_like(D)
    i = np.arange(len(D))[:, None]
    v = np.argsort(D, 1)[:, 1:k + 1]
    G[i, v] = D[i, v]
    return shortest_path(np.maximum(G, G.T), directed=False)
