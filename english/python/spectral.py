import numpy as np


def spectral(A, k=2):
    """Eigenvalues 2 to k + 1 of the Laplacian and their
    eigenvectors, which are the node coordinates."""
    L = np.diag(A.sum(1)) - A
    lam, U = np.linalg.eigh(L)
    return lam[1:k + 1], U[:, 1:k + 1]
