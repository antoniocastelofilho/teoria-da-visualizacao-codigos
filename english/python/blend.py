import numpy as np


def spectral_map(A, f):
    """f applied to the eigenvalues of the symmetric A."""
    l, E = np.linalg.eigh(A)
    return np.einsum("...ij,...j,...kj", E, f(l), E)


def blend(A, B, s):
    """Path from A to B by the mean of the logarithms."""
    return spectral_map((1 - s) * spectral_map(A, np.log)
                        + s * spectral_map(B, np.log), np.exp)
