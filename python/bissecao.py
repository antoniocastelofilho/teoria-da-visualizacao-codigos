import numpy as np


def bissecao(a, x, y, w, h):
    """Divide o retângulo em partes de áreas proporcionais
    aos valores a, em ordem decrescente."""
    if len(a) == 1:
        return [(x, y, w, h)]
    s = np.cumsum(a) / np.sum(a)
    k = 1 + np.argmax(s >= 1 / 3)
    t = s[k - 1]
    u = 1 - t
    if w >= h:
        return (bissecao(a[:k], x, y, t * w, h)
                + bissecao(a[k:], x + t * w, y, u * w, h))
    return (bissecao(a[:k], x, y, w, t * h)
            + bissecao(a[k:], x, y + t * h, w, u * h))
