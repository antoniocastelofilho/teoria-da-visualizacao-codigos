import numpy as np


def map_scales(F, lon, lat, h=1e-5):
    """Largest and smallest scale of the map (x, y) =
    F(lon, lat) at a point. Radians, sphere of radius 1."""
    a = np.subtract(F(lon + h, lat), F(lon - h, lat))
    b = np.subtract(F(lon, lat + h), F(lon, lat - h))
    J = np.c_[a / np.cos(lat), b] / (2 * h)
    return np.linalg.svd(J, compute_uv=False)
