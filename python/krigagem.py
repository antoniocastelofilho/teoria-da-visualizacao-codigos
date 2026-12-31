import numpy as np


def krigagem(X, f, x, larg, ruido=1e-3):
    """Previsão e desvio padrão nos pontos x. Covariância
    gaussiana, de larguras larg, com ruído relativo."""
    def K(a, b):
        d = (a[:, None] - b) / larg
        return np.exp(-(d**2).sum(-1) / 2)
    m, s = f.mean(), f.std()
    A = K(X, X) + ruido**2 * np.eye(len(X))
    k = K(X, x)
    w = np.linalg.solve(A, k)
    var = 1 - (k * w).sum(0)
    return m + (f - m) @ w, s * np.sqrt(np.maximum(var, 0))
