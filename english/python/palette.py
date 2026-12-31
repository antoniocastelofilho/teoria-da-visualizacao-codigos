import numpy as np


def palette(candidates, n, start):
    """Chooses n points, each one as far as possible from
    those already chosen. Returns the indices and the
    smallest distance between them."""
    away = lambda k: np.linalg.norm(
        candidates - candidates[k], axis=1)
    chosen, d, smallest = [start], away(start), np.inf
    while len(chosen) < n:
        k = d.argmax()
        smallest = min(smallest, d[k])
        chosen.append(k)
        d = np.minimum(d, away(k))
    return chosen, smallest
