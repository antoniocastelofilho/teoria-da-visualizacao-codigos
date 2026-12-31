import numpy as np


def nice_ticks(a, b, m):
    """Multiples of 1, 2 or 5 times a power of 10 in
    [a, b], with at most m intervals."""
    t = (b - a) / m
    p = 10.0 ** np.floor(np.log10(t) + 1e-12)
    q = next(c * p for c in (1, 2, 5, 10)
             if c * p >= t * (1 - 1e-12))
    i = np.ceil(a / q - 1e-9), np.floor(b / q + 1e-9)
    return np.arange(int(i[0]), int(i[1]) + 1) * q
