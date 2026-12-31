import numpy as np


def escalas_mapa(F, lon, lat, h=1e-5):
    """Maior e menor escala do mapa F(lon, lat) = (x, y) em
    um ponto. Ângulos em radianos e esfera de raio 1."""
    a = np.subtract(F(lon + h, lat), F(lon - h, lat))
    b = np.subtract(F(lon, lat + h), F(lon, lat - h))
    J = np.c_[a / np.cos(lat), b] / (2 * h)
    return np.linalg.svd(J, compute_uv=False)
