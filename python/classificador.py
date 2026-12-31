import numpy as np


def classificador(X, y, x, h=0.35):
    """Probabilidade da classe 1 nos pontos x: média dos
    rótulos y (0 ou 1) com pesos gaussianos de largura h."""
    d2 = ((x[:, None] - X) ** 2).sum(-1)
    d2 -= d2.min(1, keepdims=True)  # evita 0/0
    w = np.exp(-d2 / (2 * h * h))
    return w @ y / w.sum(1)
