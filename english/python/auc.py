import numpy as np


def auc(s, y):
    """Fraction of the pairs (positive, negative) that the
    score s puts in the right order. A tie counts half."""
    d = s[y == 1][:, None] - s[y == 0]
    return ((d > 0) + 0.5 * (d == 0)).mean()
