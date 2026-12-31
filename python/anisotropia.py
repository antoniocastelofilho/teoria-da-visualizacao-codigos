import numpy as np


def anisotropia(D):
    """Autovalores em ordem decrescente, anisotropia
    fracionária e pesos linear, planar e esférico (3x3)."""
    l = np.linalg.eigvalsh(D)[..., ::-1]
    desvio = l - l.mean(-1, keepdims=True)
    fa = np.sqrt(1.5 * (desvio**2).sum(-1) / (l**2).sum(-1))
    a, b, c = np.moveaxis(l, -1, 0)
    w = np.stack([a - b, 2 * (b - c), 3 * c], -1)
    return l, fa, w / l.sum(-1)[..., None]
