import numpy as np


def funcao(A, f):
    """f aplicada aos autovalores de A simétrica."""
    l, E = np.linalg.eigh(A)
    return np.einsum("...ij,...j,...kj", E, f(l), E)


def mistura(A, B, s):
    """Caminho de A a B pela média dos logaritmos."""
    return funcao((1 - s) * funcao(A, np.log)
                  + s * funcao(B, np.log), np.exp)
