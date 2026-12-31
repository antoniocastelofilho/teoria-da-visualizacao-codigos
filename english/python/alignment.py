import numpy as np


def alignment(x, y):
    """Smallest sum of |x_i - y_j| over the alignments."""
    D = np.full((len(x) + 1, len(y) + 1), np.inf)
    D[0, 0] = 0
    for i, a in enumerate(x):
        for j, b in enumerate(y):
            prev = min(D[i, j], D[i, j + 1], D[i + 1, j])
            D[i + 1, j + 1] = abs(a - b) + prev
    return D[-1, -1]
