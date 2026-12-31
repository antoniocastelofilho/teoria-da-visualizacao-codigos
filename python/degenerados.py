import numpy as np
from criticos import criticos


def desvio(D):
    """Vetor do desvio de matrizes simétricas 2x2."""
    a, c = D[..., 0, 0], D[..., 1, 1]
    return np.stack([(a - c) / 2, D[..., 0, 1]], -1)


def degenerados(D):
    """Pontos em que os autovalores coincidem e o índice
    do campo de direções em cada um: 1/2 ou -1/2."""
    P, J = criticos(desvio(D))
    return P, np.sign(np.linalg.det(J)) / 2


def direcao(D):
    """Ângulo do autovetor do maior autovalor."""
    d = desvio(D)
    return np.arctan2(d[..., 1], d[..., 0]) / 2
