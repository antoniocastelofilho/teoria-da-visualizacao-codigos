import numpy as np


def procrustes(Y, Z):
    """Move Y, por rotação, reflexão e translação, para o
    mais perto possível de Z."""
    a, b = Y.mean(0), Z.mean(0)
    U, _, Vt = np.linalg.svd((Y - a).T @ (Z - b))
    return (Y - a) @ U @ Vt + b
