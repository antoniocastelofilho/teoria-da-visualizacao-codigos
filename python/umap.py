import numpy as np


def pesos(D, k):
    """Pesos do UMAP: exp(-(d - rho)/sigma) nos k vizinhos, com soma
    log2(k) em cada item, e a união das duas direções."""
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


def umap(D, k, Y, passos=300, negativos=5, a=1.577, b=.895, semente=0):
    """UMAP simplificado: sorteia ligações, que atraem, e pares ao acaso,
    que se repelem. Os valores de a e b são os de distância mínima 0,1."""
    g = np.random.default_rng(semente)
    n = len(D)
    I, J = np.nonzero(W := pesos(D, k))
    w = W[I, J]
    Y = 10 * Y / abs(Y).max()
    for t in range(passos):
        e = g.permutation(np.flatnonzero(g.random(len(w)) < w))
        for lote in np.array_split(e, 1 + len(e) // n):
            i, j = I[lote], J[lote]
            dY = np.zeros_like(Y)
            u = Y[i] - Y[j]
            r = (u**2).sum(1) + 1e-6
            F = ((-2 * a * b * r**(b - 1) / (1 + a * r**b))[:, None] * u).clip(-4, 4)
            np.add.at(dY, i, F)
            np.add.at(dY, j, -F)
            for _ in range(negativos):
                u = Y[i] - Y[g.integers(n, size=len(i))]
                r = (u**2).sum(1) + 1e-3
                np.add.at(dY, i, ((2 * b / (r * (1 + a * r**b)))[:, None] * u).clip(-4, 4))
            Y = Y + (1 - t / passos) * dY
    return Y - Y.mean(0)
