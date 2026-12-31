import numpy as np


def calibracao(p, y, b):
    """Diagrama de calibração em b classes: nota média,
    fração de positivos, itens; e o erro médio."""
    j = np.minimum((p * b).astype(int), b - 1)
    n = np.bincount(j, minlength=b)
    P, Y = (np.bincount(j, v, b) for v in (p, y))
    erro = abs(Y - P).sum() / len(p)
    k = n > 0
    return P[k] / n[k], Y[k] / n[k], n[k], erro
