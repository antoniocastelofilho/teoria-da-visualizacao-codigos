import numpy as np
from affinities import affinities


def gradient(P, Y):
    # book
    u = Y[:, None] - Y
    s = 1 / (1 + (u**2).sum(-1))
    np.fill_diagonal(s, 0)
    Q = s / s.sum()
    G = 4 * (((P - Q) * s)[:, :, None] * u).sum(1)
    # end
    return G, Q


def tsne(D, perplexity, Y, steps=600, exaggeration=12):
    """Exact t-SNE, from the distances D and the initial positions Y.
    Returns the positions and the divergence. Cost of n^2 per step."""
    n = len(D)
    P = affinities(D, perplexity)
    P = (P + P.T) / (2 * n)
    Y = Y / Y[:, 0].std() * 1e-4
    V, gain, rate = np.zeros_like(Y), np.ones_like(Y), max(n / exaggeration, 50)
    for t in range(steps):
        F = exaggeration if t < 200 else 1
        # the same as gradient(F * P, Y), without storing the differences
        a = (Y**2).sum(1)
        s = 1 / (1 + np.maximum(a[:, None] + a - 2 * Y @ Y.T, 0))
        np.fill_diagonal(s, 0)
        Q = s / s.sum()
        W = (F * P - Q) * s
        G = 4 * (W.sum(1)[:, None] * Y - W @ Y)
        gain = np.maximum(np.where(G * V < 0, gain + .2, gain * .8), .01)
        V = (.5 if t < 200 else .8) * V - rate * gain * G
        Y = Y + V
        Y = Y - Y.mean(0)
    p = P > 0
    return Y, (P[p] * np.log(P[p] / Q[p])).sum()
