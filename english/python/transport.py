import numpy as np
from rk4 import rk4


def transport(v, div, x, logp, T, n):
    """Carries points and their log-density along the flow."""
    def w(y, t):
        z = y[:, :-1]
        return np.c_[v(z, t), -div(z, t)]
    y = rk4(w, np.c_[x, logp], T / n, n)[-1]
    return y[:, :-1], y[:, -1]
