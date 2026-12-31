import numpy as np


def stream(F, mode="calm"):
    """Outlines of the bands F[i, t]. The baseline is zero,
    the symmetric one or the one with the least slope."""
    S = np.vstack([0 * F[0], np.cumsum(F, 0)])
    if mode == "symmetric":
        return S - S[-1] / 2
    if mode == "calm":
        return S - (S - S[:, :1]).mean(0)
    return S
