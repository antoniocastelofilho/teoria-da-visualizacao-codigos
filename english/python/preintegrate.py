import numpy as np


def preintegrate(tau, color, v, step, n=64):
    """Tables of light and opacity of a segment where the
    field goes from v[i], in front, to v[j], behind."""
    a, b = np.meshgrid(v, v, indexing="ij")
    L, T = np.zeros(a.shape), np.ones(a.shape)
    for w in (np.arange(n) + .5) / n:
        f = (1 - w) * a + w * b
        alpha = 1 - np.exp(-tau(f) * step / n)
        L += T * alpha * color(f)
        T *= 1 - alpha
    return L, 1 - T
