import numpy as np


def reducao(t, y, w):
    """Itens que bastam para desenhar em w colunas:
    primeiro, último, mínimo e máximo de cada uma."""
    c = ((t - t[0]) / (t[-1] - t[0]) * w).astype(int)
    c = np.minimum(c, w - 1)
    fica = set()
    for j in np.unique(c):
        i = np.flatnonzero(c == j)
        v = y[i]
        fica |= {i[0], i[-1], i[v.argmin()], i[v.argmax()]}
    return np.array(sorted(fica))
