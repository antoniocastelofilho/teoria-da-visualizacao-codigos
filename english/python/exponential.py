import numpy as np


def exponential(y, a):
    """Exponential average with memory a, bias-corrected."""
    s, r = 0.0, np.empty(len(y))
    for i, v in enumerate(y):
        s = a * s + (1 - a) * v
        r[i] = s / (1 - a ** (i + 1))
    return r
