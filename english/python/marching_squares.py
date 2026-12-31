import numpy as np


# book
def links(g, decide=True):
    """Pairs (exit, entry) of cell sides to be linked."""
    s = g > 0
    cut = [i for i in range(4) if s[i] != s[(i + 1) % 4]]
    saddle = g[0] * g[2] - g[1] * g[3]
    D = g[0] + g[2] - g[1] - g[3]
    join = len(cut) == 4 and decide and saddle * D > 0
    pairs = []
    for i in cut:
        if not s[i]:             # i is an entry
            j = (i + (-1 if join else 1)) % 4
            if j not in cut:
                j = next(k for k in cut if k != i)
            pairs.append((j, i))
    return pairs
# end


def marching_squares(f, c, decide=True):
    """Segments of the isoline f = c on the grid of step 1,
    with the larger values on the left."""
    corner = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])

    def point(v, g, i):
        # same order in the two neighboring cells
        j = (i + 1) % 4
        a, b = (i, j) if i < 2 else (j, i)
        return v[a] + g[a] / (g[a] - g[b]) * (v[b] - v[a])

    S = []
    for cell in np.ndindex(f.shape[0] - 1, f.shape[1] - 1):
        v = cell + corner
        g = f[v[:, 0], v[:, 1]] - c
        S += [(point(v, g, j), point(v, g, i))
              for j, i in links(g, decide)]
    return np.array(S).reshape(-1, 2, 2)
