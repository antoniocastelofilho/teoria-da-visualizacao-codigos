import numpy as np


def ultrametrica(D):
    """Altura em que cada par se junta na ligação simples:
    o menor valor possível do maior passo de um caminho."""
    U = D.copy()
    for k in range(len(U)):
        U = np.minimum(U, np.maximum(U[:, k, None], U[k]))
    return U
