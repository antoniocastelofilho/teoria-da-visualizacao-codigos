from itertools import combinations
from math import comb


# book
def shapley(v, d):
    """Shapley values of a game with d players.
    v takes a set (frozenset) and returns a number."""
    phi = [0.0] * d
    for j in range(d):
        others = [i for i in range(d) if i != j]
        for s in range(d):
            for S in combinations(others, s):
                S = frozenset(S)
                gain = v(S | {j}) - v(S)
                phi[j] += gain / (d * comb(d - 1, s))
    return phi
# end
