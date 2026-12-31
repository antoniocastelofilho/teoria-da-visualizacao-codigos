import numpy as np


def mancha(centro, S, foco):
    """Centro e covariância, na tela, de uma gaussiana dada
    em coordenadas da câmera."""
    x, y, z = centro
    J = foco / z * np.array([[1, 0, -x / z],
                             [0, 1, -y / z]])
    return foco * np.array([x, y]) / z, J @ S @ J.T
