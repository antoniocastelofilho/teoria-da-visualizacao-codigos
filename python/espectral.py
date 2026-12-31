import numpy as np


def espectral(A, k=2):
    """Autovalores 2 a k + 1 do laplaciano e os seus
    autovetores, que são as coordenadas dos nós."""
    L = np.diag(A.sum(1)) - A
    lam, U = np.linalg.eigh(L)
    return lam[1:k + 1], U[:, 1:k + 1]
