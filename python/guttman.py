import numpy as np


def guttman(D, Y):
    """Um passo da majoração do estresse: cada ponto vai
    para a média dos lugares que os outros lhe indicam."""
    n = len(Y)
    d = np.linalg.norm(Y[:, None] - Y, axis=-1)
    R = np.divide(D, d, out=np.zeros((n, n)), where=d > 0)
    return (R.sum(1)[:, None] * Y - R @ Y) / n


def estresse(D, Y):
    """Soma, nos pares, dos quadrados dos erros."""
    d = np.linalg.norm(Y[:, None] - Y, axis=-1)
    return ((D - d)**2).sum() / 2
