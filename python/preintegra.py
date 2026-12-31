import numpy as np


def preintegra(tau, cor, v, passo, n=64):
    """Tabelas da luz e da opacidade de um trecho em que
    o campo vai de v[i], na frente, a v[j], atrás."""
    a, b = np.meshgrid(v, v, indexing="ij")
    L, T = np.zeros(a.shape), np.ones(a.shape)
    for w in (np.arange(n) + .5) / n:
        f = (1 - w) * a + w * b
        alfa = 1 - np.exp(-tau(f) * passo / n)
        L += T * alfa * cor(f)
        T *= 1 - alfa
    return L, 1 - T
