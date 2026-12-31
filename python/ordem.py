import numpy as np


def ordem_observada(A):
    """Ordem, valor extrapolado e erro estimado do último,
    de resultados com passos h, h/2, h/4, ..."""
    A = np.asarray(A, float)
    d = np.diff(A)
    p = np.log2(np.abs(d[:-1] / d[1:]))
    ganho = d[1:] / (2**p - 1)
    return p, A[2:] + ganho, np.abs(ganho)
