import numpy as np


def integra(tau, cor, passo, corte=1.):
    """Luz e opacidade ao longo do último eixo,
    da frente para trás, com um valor por trecho."""
    alfa = 1 - np.exp(-tau * passo)
    L = np.zeros(tau.shape[:-1])
    A = np.zeros(tau.shape[:-1])
    for k in range(tau.shape[-1]):
        L = L + (1 - A) * alfa[..., k] * cor[..., k]
        A = A + (1 - A) * alfa[..., k]
        if A.min() >= corte:
            break
    return L, A
