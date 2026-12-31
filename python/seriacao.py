import numpy as np


def seriacao(S):
    """Ordem pelo segundo autovetor do laplaciano da
    matriz de semelhanças S, simétrica e S >= 0."""
    L = np.diag(S.sum(0)) - S
    return np.argsort(np.linalg.eigh(L)[1][:, 1])
