import numpy as np


def piramide(f):
    """Mínimos e máximos das células, em níveis cada vez menores."""
    lo = hi = f
    for e in range(3):                     # extremos em cada célula
        n = lo.shape[e]
        a, b = np.arange(n - 1), np.arange(1, n)
        lo = np.minimum(lo.take(a, e), lo.take(b, e))
        hi = np.maximum(hi.take(a, e), hi.take(b, e))
    niveis = [(lo, hi)]
    while max(lo.shape) > 1:
        for e in range(3):                 # junta de duas em duas
            i = np.arange(0, lo.shape[e], 2)
            lo = np.minimum.reduceat(lo, i, e)
            hi = np.maximum.reduceat(hi, i, e)
        niveis.append((lo, hi))
    return niveis


def celulas_ativas(niveis, c):
    """Células com mínimo <= c < máximo e número de consultas."""
    cel, visitas = np.zeros((1, 3), int), 0
    for m, (lo, hi) in enumerate(reversed(niveis)):
        if m > 0:                          # os oito filhos
            filhos = np.array(list(np.ndindex(2, 2, 2)))
            cel = (2 * cel[:, None] + filhos).reshape(-1, 3)
            cel = cel[(cel < lo.shape).all(1)]
        visitas += len(cel)
        i = tuple(cel.T)
        cel = cel[(lo[i] <= c) & (c < hi[i])]
    return cel, visitas
