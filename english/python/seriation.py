import numpy as np


def seriation(S):
    """Order by the second eigenvector of the Laplacian of
    the similarity matrix S, symmetric with S >= 0."""
    L = np.diag(S.sum(0)) - S
    return np.argsort(np.linalg.eigh(L)[1][:, 1])
