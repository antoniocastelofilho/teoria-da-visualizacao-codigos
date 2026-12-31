import numpy as np


def exponencial(y, a):
    """Média exponencial de memória a, com correção."""
    s, r = 0.0, np.empty(len(y))
    for i, v in enumerate(y):
        s = a * s + (1 - a) * v
        r[i] = s / (1 - a ** (i + 1))
    return r
