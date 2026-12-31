import numpy as np


def componentes(X, k):
    """Coordenadas, direções e variâncias das k primeiras
    componentes principais. As linhas de X são os itens."""
    X = X - X.mean(0)
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    return X @ Vt[:k].T, Vt[:k].T, s**2 / (len(X) - 1)
