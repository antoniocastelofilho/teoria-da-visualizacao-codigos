import numpy as np


def pyramid(f):
    """Minima and maxima of the cells, in ever smaller levels."""
    lo = hi = f
    for e in range(3):                     # extremes in each cell
        n = lo.shape[e]
        a, b = np.arange(n - 1), np.arange(1, n)
        lo = np.minimum(lo.take(a, e), lo.take(b, e))
        hi = np.maximum(hi.take(a, e), hi.take(b, e))
    levels = [(lo, hi)]
    while max(lo.shape) > 1:
        for e in range(3):                 # merges them two by two
            i = np.arange(0, lo.shape[e], 2)
            lo = np.minimum.reduceat(lo, i, e)
            hi = np.maximum.reduceat(hi, i, e)
        levels.append((lo, hi))
    return levels


def active_cells(levels, c):
    """Cells with minimum <= c < maximum, and number of queries."""
    cells, visits = np.zeros((1, 3), int), 0
    for m, (lo, hi) in enumerate(reversed(levels)):
        if m > 0:                          # the eight children
            children = np.array(list(np.ndindex(2, 2, 2)))
            cells = (2 * cells[:, None] + children).reshape(-1, 3)
            cells = cells[(cells < lo.shape).all(1)]
        visits += len(cells)
        i = tuple(cells.T)
        cells = cells[(lo[i] <= c) & (c < hi[i])]
    return cells, visits
