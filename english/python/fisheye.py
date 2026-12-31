import numpy as np


def fisheye(X, focus, M):
    """Fisheye on the disk of radius 1 around the focus:
    magnifies M times at the center and keeps the border."""
    u = X - focus
    r = np.linalg.norm(u, axis=-1, keepdims=True)
    g = M / (1 + (M - 1) * r)
    return focus + u * np.where(r < 1, g, 1)
