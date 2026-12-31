import numpy as np


def ocupacao(pontos, forma):
    """Conta os pontos de [0, 1)^2 em cada pixel e devolve a
    contagem e a fração dos pontos que fica encoberta."""
    i, j = (pontos * forma).astype(int).T
    n = np.zeros(forma, int)
    np.add.at(n, (i, j), 1)
    return n, 1 - (n > 0).sum() / len(pontos)
