import numpy as np


def permutation_test(d, B, g):
    """P-value of the differences d between two conditions
    on the same person, from random flips of their signs."""
    s = g.choice([-1, 1], size=(B, len(d)))
    t = abs((s * d).mean(1))
    return (1 + (t >= abs(d.mean()) - 1e-12).sum()) / (1 + B)
