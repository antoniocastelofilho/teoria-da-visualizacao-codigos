import numpy as np


def integrate(tau, color, step, cutoff=1.):
    """Light and opacity along the last axis, front to back,
    with one value per segment."""
    alpha = 1 - np.exp(-tau * step)
    L = np.zeros(tau.shape[:-1])
    A = np.zeros(tau.shape[:-1])
    for k in range(tau.shape[-1]):
        L = L + (1 - A) * alpha[..., k] * color[..., k]
        A = A + (1 - A) * alpha[..., k]
        if A.min() >= cutoff:
            break
    return L, A
