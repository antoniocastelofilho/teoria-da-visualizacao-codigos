import numpy as np


def movel(y, k):
    """Média móvel com k vizinhos de cada lado, menos nas
    pontas, onde a janela é cortada."""
    S = np.r_[0, np.cumsum(y)]
    i = np.arange(len(y))
    a = np.maximum(i - k, 0)
    b = np.minimum(i + k + 1, len(y))
    return (S[b] - S[a]) / (b - a)
