import numpy as np


def velocidade(x, t, dados):
    """Campo que leva a normal padrão (t = 0) aos dados
    (t = 1), nos pontos x, para 0 <= t < 1."""
    d2 = ((x[:, None] - t * dados)**2).sum(-1)
    e = -d2 / (2 * (1 - t)**2)
    p = np.exp(e - e.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    return (p @ dados - x) / (1 - t)
