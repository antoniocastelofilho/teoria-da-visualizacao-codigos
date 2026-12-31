import numpy as np


def weights(D, k):
    """UMAP weights: exp(-(d - rho)/sigma) on the k neighbors, with sum
    log2(k) for each item, and the union of the two directions."""
    n = len(D)
    v = np.argsort(D, 1)[:, 1:k + 1]
    W = np.zeros((n, n))
    for i in range(n):
        d = D[i, v[i]] - D[i, v[i, 0]]
        a, b = 1e-6 * d.max() + 1e-12, 1e3 * d.max() + 1e-9
        for _ in range(60):
            s = np.sqrt(a * b)
            a, b = (s, b) if np.exp(-d / s).sum() < np.log2(k) else (a, s)
        W[i, v[i]] = np.exp(-d / s)
    return W + W.T - W * W.T


def umap(D, k, Y, steps=300, negatives=5, a=1.577, b=.895, seed=0):
    """Simplified UMAP: samples edges, which attract, and random pairs,
    which repel. The values of a and b are those of minimum distance 0.1."""
    g = np.random.default_rng(seed)
    n = len(D)
    I, J = np.nonzero(W := weights(D, k))
    w = W[I, J]
    Y = 10 * Y / abs(Y).max()
    for t in range(steps):
        e = g.permutation(np.flatnonzero(g.random(len(w)) < w))
        for batch in np.array_split(e, 1 + len(e) // n):
            i, j = I[batch], J[batch]
            dY = np.zeros_like(Y)
            u = Y[i] - Y[j]
            r = (u**2).sum(1) + 1e-6
            F = ((-2 * a * b * r**(b - 1) / (1 + a * r**b))[:, None] * u).clip(-4, 4)
            np.add.at(dY, i, F)
            np.add.at(dY, j, -F)
            for _ in range(negatives):
                u = Y[i] - Y[g.integers(n, size=len(i))]
                r = (u**2).sum(1) + 1e-3
                np.add.at(dY, i, ((2 * b / (r * (1 + a * r**b)))[:, None] * u).clip(-4, 4))
            Y = Y + (1 - t / steps) * dY
    return Y - Y.mean(0)
