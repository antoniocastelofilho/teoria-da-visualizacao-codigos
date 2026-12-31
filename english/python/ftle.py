import numpy as np
from rk4 import rk4


def ftle(v, X, Y, t, T, n):
    """Finite-time Lyapunov exponent on a grid, from the
    differences between neighboring particles."""
    x = rk4(v, np.stack([X, Y], -1), T / n, n, t)[-1]
    dx, dy = X[1, 0] - X[0, 0], Y[0, 1] - Y[0, 0]
    D = np.gradient(x, dx, dy, axis=(0, 1))
    D = np.stack(D, -1)
    s = np.linalg.norm(D, 2, axis=(-2, -1))
    return np.log(s) / abs(T)
