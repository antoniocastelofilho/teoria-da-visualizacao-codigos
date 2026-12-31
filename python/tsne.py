import numpy as np
from afinidades import afinidades


def gradiente(P, Y):
    # livro
    u = Y[:, None] - Y
    s = 1 / (1 + (u**2).sum(-1))
    np.fill_diagonal(s, 0)
    Q = s / s.sum()
    G = 4 * (((P - Q) * s)[:, :, None] * u).sum(1)
    # fim
    return G, Q


def tsne(D, perplexidade, Y, passos=600, exagero=12):
    """t-SNE exato, a partir das distâncias D e das posições iniciais Y.
    Devolve as posições e a divergência. Custo de n^2 por passo."""
    n = len(D)
    P = afinidades(D, perplexidade)
    P = (P + P.T) / (2 * n)
    Y = Y / Y[:, 0].std() * 1e-4
    V, ganho, taxa = np.zeros_like(Y), np.ones_like(Y), max(n / exagero, 50)
    for t in range(passos):
        F = exagero if t < 200 else 1
        # o mesmo que gradiente(F * P, Y), sem guardar as diferenças
        a = (Y**2).sum(1)
        s = 1 / (1 + np.maximum(a[:, None] + a - 2 * Y @ Y.T, 0))
        np.fill_diagonal(s, 0)
        Q = s / s.sum()
        W = (F * P - Q) * s
        G = 4 * (W.sum(1)[:, None] * Y - W @ Y)
        ganho = np.maximum(np.where(G * V < 0, ganho + .2, ganho * .8), .01)
        V = (.5 if t < 200 else .8) * V - taxa * ganho * G
        Y = Y + V
        Y = Y - Y.mean(0)
    p = P > 0
    return Y, (P[p] * np.log(P[p] / Q[p])).sum()
