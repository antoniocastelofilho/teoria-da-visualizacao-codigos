import numpy as np


def splat(center, S, focal):
    """Center and covariance, on the screen, of a Gaussian
    given in camera coordinates."""
    x, y, z = center
    J = focal / z * np.array([[1, 0, -x / z],
                              [0, 1, -y / z]])
    return focal * np.array([x, y]) / z, J @ S @ J.T
