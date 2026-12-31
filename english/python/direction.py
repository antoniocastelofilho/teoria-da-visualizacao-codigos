import numpy as np


# book
def direction_levels(A):
    """Layer of each node: 0 at the sources and, elsewhere,
    one more than the highest among those pointing to it."""
    n = len(A)
    c = np.zeros(n, int)
    for _ in range(n):
        new = np.where(A, c[:, None] + 1, 0).max(0)
        if (new == c).all():
            return c
        c = new
    raise ValueError("the graph has a cycle")
# end


def barycenter(A, c, sweeps=10):
    """Order of the nodes in each layer: each one moves to the mean
    of its neighbors in the previous layer and, on the way back,
    in the next one. Assumes edges only between adjacent layers."""
    C = [np.flatnonzero(c == k) for k in range(c.max() + 1)]
    for v in range(sweeps):
        M, K = (A.T, range(1, len(C))) if v % 2 == 0 else (A, range(len(C) - 2, -1, -1))
        for k in K:
            fixed = C[k - 1] if v % 2 == 0 else C[k + 1]
            B = M[np.ix_(C[k], fixed)]
            g = B.sum(1)
            m = np.where(g > 0, B @ np.arange(len(fixed)) / np.maximum(g, 1), np.arange(len(C[k])))
            C[k] = C[k][np.argsort(m, kind="stable")]
    return C


def layer_crossings(A, C):
    """Number of crossings between adjacent layers."""
    t = 0
    for a, b in zip(C, C[1:]):
        i, j = np.nonzero(A[np.ix_(a, b)])
        t += (((i[:, None] - i) * (j[:, None] - j)) < 0).sum() // 2
    return int(t)
