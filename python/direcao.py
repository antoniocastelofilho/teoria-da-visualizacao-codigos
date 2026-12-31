import numpy as np


# livro
def niveis_direcao(A):
    """Camada de cada nó: 0 nas fontes e, nos outros, uma a
    mais que a maior dos que apontam para ele."""
    n = len(A)
    c = np.zeros(n, int)
    for _ in range(n):
        novo = np.where(A, c[:, None] + 1, 0).max(0)
        if (novo == c).all():
            return c
        c = novo
    raise ValueError("a rede tem um ciclo")
# fim


def baricentro(A, c, voltas=10):
    """Ordem dos nós em cada camada: cada um vai para a média
    dos vizinhos na camada anterior e, na volta, na seguinte.
    Supõe ligações só entre camadas seguidas."""
    C = [np.flatnonzero(c == k) for k in range(c.max() + 1)]
    for v in range(voltas):
        M, K = (A.T, range(1, len(C))) if v % 2 == 0 else (A, range(len(C) - 2, -1, -1))
        for k in K:
            fixa = C[k - 1] if v % 2 == 0 else C[k + 1]
            B = M[np.ix_(C[k], fixa)]
            g = B.sum(1)
            m = np.where(g > 0, B @ np.arange(len(fixa)) / np.maximum(g, 1), np.arange(len(C[k])))
            C[k] = C[k][np.argsort(m, kind="stable")]
    return C


def cruzamentos_camadas(A, C):
    """Número de cruzamentos entre camadas seguidas."""
    t = 0
    for a, b in zip(C, C[1:]):
        i, j = np.nonzero(A[np.ix_(a, b)])
        t += (((i[:, None] - i) * (j[:, None] - j)) < 0).sum() // 2
    return int(t)
