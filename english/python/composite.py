import numpy as np


def composite(colors, alphas):
    """Composites layers, front to back.
    Returns the associated color and the opacity."""
    C, A = np.zeros(3), 0.
    for c, a in zip(colors, alphas):
        C = C + (1 - A) * a * np.asarray(c)
        A = A + (1 - A) * a
    return C, A
