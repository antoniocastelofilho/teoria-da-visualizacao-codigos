import numpy as np
from scipy.sparse.csgraph import shortest_path
# distâncias ao longo dos dados
def geodesicas(D, k):
    """Caminhos mínimos no grafo que liga cada item aos
    seus k vizinhos. Infinito se o grafo é desconexo."""
    G = np.zeros_like(D)
    i = np.arange(len(D))[:, None]
    v = np.argsort(D, 1)[:, 1:k + 1]
    G[i, v] = D[i, v]
    return shortest_path(np.maximum(G, G.T), directed=False)
