import numpy as np


def melhor_ordem(C):
    """Ordem de menor soma de C[i, j] entre vizinhos, pela
    melhor sequência em cada subconjunto de itens."""
    d = len(C)
    V = np.full((2**d, d), np.inf)
    de = np.zeros((2**d, d), int)
    V[2 ** np.arange(d), np.arange(d)] = 0
    for s in range(1, 2**d):
        for j in range(d):
            if not s >> j & 1:
                c = V[s] + C[:, j]
                t = s | 1 << j
                de[t, j], V[t, j] = c.argmin(), c.min()
    s = 2**d - 1
    o = [int(V[s].argmin())]
    for _ in range(d - 1):
        i = de[s, o[-1]]
        s ^= 1 << o[-1]
        o.append(int(i))
    return o
