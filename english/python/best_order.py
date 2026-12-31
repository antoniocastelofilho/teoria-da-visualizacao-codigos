import numpy as np


def best_order(C):
    """Order with the least sum of C[i, j] over neighbors,
    from the best sequence in each subset of items."""
    d = len(C)
    V = np.full((2**d, d), np.inf)
    came = np.zeros((2**d, d), int)
    V[2 ** np.arange(d), np.arange(d)] = 0
    for s in range(1, 2**d):
        for j in range(d):
            if not s >> j & 1:
                c = V[s] + C[:, j]
                t = s | 1 << j
                came[t, j], V[t, j] = c.argmin(), c.min()
    s = 2**d - 1
    o = [int(V[s].argmin())]
    for _ in range(d - 1):
        i = came[s, o[-1]]
        s ^= 1 << o[-1]
        o.append(int(i))
    return o
