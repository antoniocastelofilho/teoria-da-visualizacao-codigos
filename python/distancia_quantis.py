import numpy as np


def distancia_quantis(x, y):
    """Área entre as acumuladas de x e de y."""
    t = np.sort(np.concatenate([x, y]))
    F, G = (np.searchsorted(np.sort(z), t[:-1], "right")
            / len(z) for z in (x, y))
    return (abs(F - G) * np.diff(t)).sum()
