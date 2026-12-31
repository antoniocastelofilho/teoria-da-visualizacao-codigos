from itertools import combinations
from math import comb


# livro
def shapley(v, d):
    """Valores de Shapley de um jogo com d participantes.
    v recebe um conjunto (frozenset) e devolve um número."""
    phi = [0.0] * d
    for j in range(d):
        outros = [i for i in range(d) if i != j]
        for s in range(d):
            for S in combinations(outros, s):
                S = frozenset(S)
                ganho = v(S | {j}) - v(S)
                phi[j] += ganho / (d * comb(d - 1, s))
    return phi
# fim
