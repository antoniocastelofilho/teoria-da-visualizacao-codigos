import numpy as np


def nomes_grupos(N, r, quantas=3):
    """Colunas mais próprias de cada grupo. N[i, j] conta a
    palavra j no texto i, e r[i] é o grupo do texto."""
    G = np.array([N[r == g].sum(0) for g in np.unique(r)])
    p = G / G.sum(1, keepdims=True)
    raro = np.log(len(G) / (G > 0).sum(0).clip(1))
    return np.argsort(-p * raro, 1)[:, :quantas]
