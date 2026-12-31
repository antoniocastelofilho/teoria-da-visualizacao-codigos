import numpy as np


def rk4(v, x, h, n, t=0.):
    """Points of the solution of x' = v(x, t), in n steps."""
    X = [np.asarray(x, float)]
    for _ in range(n):
        x = X[-1]
        a = v(x, t)
        b = v(x + h / 2 * a, t + h / 2)
        c = v(x + h / 2 * b, t + h / 2)
        d = v(x + h * c, t + h)
        X.append(x + h / 6 * (a + 2 * b + 2 * c + d))
        t += h
    return np.array(X)
