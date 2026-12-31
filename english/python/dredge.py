"""Searches all pairs of filters for the subgroup with the highest rate."""
from itertools import combinations
import numpy as np
from cube import cube


def dredge(K, y, b, min_items):
    """K: bin of each item (rows) in each variable (columns), from 0 to b - 1.
    y: response 0 or 1. Returns the largest standardized deviation of the rate among subgroups
    with at least `min_items` items, the filter that gives it and the number of filters seen."""
    p, best, n_seen = y.mean(), (-np.inf, None), 0
    i, j = np.triu_indices(b + 1, 1)
    for u, v in combinations(range(K.shape[1]), 2):
        n, a = (cube(K[q, u], K[q, v], b) for q in (slice(None), y == 1))
        n, a = ((S[j] - S[i])[:, j] - (S[j] - S[i])[:, i] for S in (n, a))
        z = np.where(n >= min_items, (a - n * p) / np.sqrt(np.maximum(n, 1) * p * (1 - p)), -np.inf)
        n_seen += int((n >= min_items).sum())
        k = np.unravel_index(z.argmax(), z.shape)
        if z[k] > best[0]:
            best = z[k], (u, i[k[0]], j[k[0]], v, i[k[1]], j[k[1]])
    return (*best, n_seen)


def apply_filter(K, f):
    """Items that pass the filter."""
    u, i, j, v, k, l = f
    return (K[:, u] >= i) & (K[:, u] < j) & (K[:, v] >= k) & (K[:, v] < l)
