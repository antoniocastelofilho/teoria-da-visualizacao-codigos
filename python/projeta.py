import numpy as np


def projeta(P, olho, alvo, d=1, cima=(0, 0, 1)):
    """Posição na tela e profundidade dos pontos P.
    A tela está à distância d do olho."""
    w = np.subtract(olho, alvo) / np.linalg.norm(
        np.subtract(olho, alvo))
    u = np.cross(cima, w)
    u = u / np.linalg.norm(u)
    q = P - np.asarray(olho)
    z = -q @ w
    tela = np.stack([q @ u, q @ np.cross(w, u)], 1)
    return d * tela / z[:, None], z
