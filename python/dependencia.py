import numpy as np


def dependencia(f, X, j, valores):
    """Curvas de f quando a coluna j recebe cada valor, uma
    por item. A média delas é a dependência parcial."""
    C = np.empty((len(X), len(valores)))
    for k, t in enumerate(valores):
        Z = X.copy()
        Z[:, j] = t
        C[:, k] = f(Z)
    return C, C.mean(0)
