import numpy as np


def fluxo(F, modo="calmo"):
    """Contornos das faixas F[i, t]. A linha de base é
    zero, a simétrica ou a de menor inclinação."""
    S = np.vstack([0 * F[0], np.cumsum(F, 0)])
    if modo == "simetrico":
        return S - S[-1] / 2
    if modo == "calmo":
        return S - (S - S[:, :1]).mean(0)
    return S
