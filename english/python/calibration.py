import numpy as np


def calibration(p, y, b):
    """Calibration diagram with b bins: mean score, fraction
    of positives, items; and the mean error."""
    j = np.minimum((p * b).astype(int), b - 1)
    n = np.bincount(j, minlength=b)
    P, Y = (np.bincount(j, v, b) for v in (p, y))
    error = abs(Y - P).sum() / len(p)
    k = n > 0
    return P[k] / n[k], Y[k] / n[k], n[k], error
