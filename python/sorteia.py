import numpy as np


def sorteia(X, k, semente=0):
    """Projeção linear ao acaso das linhas de X em R^k, que
    em média conserva os quadrados das distâncias."""
    g = np.random.default_rng(semente)
    return X @ g.standard_normal((X.shape[1], k)) / np.sqrt(k)
