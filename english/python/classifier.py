import numpy as np


def classifier(X, y, x, h=0.35):
    """Probability of class 1 at the points x: mean of the
    labels y (0 or 1) with Gaussian weights of width h."""
    d2 = ((x[:, None] - X) ** 2).sum(-1)
    d2 -= d2.min(1, keepdims=True)  # avoids 0/0
    w = np.exp(-d2 / (2 * h * h))
    return w @ y / w.sum(1)
