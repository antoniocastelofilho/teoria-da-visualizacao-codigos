import numpy as np


def lineup(x, y, m, g):
    """Lineup of m plots: the data in a random position and,
    in the others, y in shuffled order."""
    position = g.integers(m)
    Y = [y if k == position else g.permutation(y)
         for k in range(m)]
    return [(x, v) for v in Y], position
