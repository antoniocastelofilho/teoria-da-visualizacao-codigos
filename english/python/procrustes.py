import numpy as np


def procrustes(Y, Z):
    """Moves Y, by rotation, reflection and translation, as
    close as possible to Z."""
    a, b = Y.mean(0), Z.mean(0)
    U, _, Vt = np.linalg.svd((Y - a).T @ (Z - b))
    return (Y - a) @ U @ Vt + b
