import numpy as np


def indice(V):
    """Índice de Poincaré em cada célula da grade, do
    campo interpolado. V[i, j] é o vetor no vértice."""
    z = V[..., 0] + 1j * V[..., 1]
    volta = [z[:-1, :-1], z[1:, :-1], z[1:, 1:], z[:-1, 1:]]
    giro = sum(np.angle(b / a) for a, b in
               zip(volta, volta[1:] + volta[:1]))
    return np.rint(giro / (2 * np.pi)).astype(int)
