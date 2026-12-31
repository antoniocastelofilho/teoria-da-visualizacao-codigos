import numpy as np


def acaso(X, vezes=20, q=.95, semente=0):
    """Variâncias que as componentes teriam se as colunas
    não se relacionassem: cada coluna é embaralhada."""
    g = np.random.default_rng(semente)
    X = X - X.mean(0)
    s = [np.linalg.svd(g.permuted(X, axis=0),
                       compute_uv=False)
         for _ in range(vezes)]
    return np.quantile(s, q, axis=0)**2 / (len(X) - 1)
