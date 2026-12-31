import numpy as np


def project(P, eye, target, d=1, up=(0, 0, 1)):
    """Position on the screen and depth of the points P.
    The screen is at distance d from the eye."""
    w = np.subtract(eye, target) / np.linalg.norm(
        np.subtract(eye, target))
    u = np.cross(up, w)
    u = u / np.linalg.norm(u)
    q = P - np.asarray(eye)
    z = -q @ w
    screen = np.stack([q @ u, q @ np.cross(w, u)], 1)
    return d * screen / z[:, None], z
