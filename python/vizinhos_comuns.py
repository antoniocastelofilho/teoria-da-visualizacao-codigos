import numpy as np
from scipy.spatial import cKDTree


def vizinhos_comuns(X, Y, k=10):
    """Fração, por item, dos k vizinhos mais próximos em X
    que continuam entre os k mais próximos em Y."""
    def viz(Z):
        q = cKDTree(Z).query(Z, k + 1)[1]
        # o próprio item sai, mesmo que haja pontos repetidos
        return [set([j for j in l if j != i][:k]) for i, l in enumerate(q)]
    return np.array([len(a & b) / k for a, b in zip(viz(X), viz(Y))])
