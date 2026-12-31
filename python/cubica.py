import numpy as np


def cubica(f, x):
    """Interpolação de Catmull e Rom nos pontos x, em unidades
    do passo. Os pontos ficam a uma célula ou mais do bordo."""
    i = np.clip(x.astype(int), 1, np.array(f.shape) - 3)
    t = x - i
    w = [(-t + 2*t**2 - t**3) / 2, (2 - 5*t**2 + 3*t**3) / 2,
         (t + 4*t**2 - 3*t**3) / 2, (t**3 - t**2) / 2]
    soma = 0
    for c in np.ndindex((4,) * f.ndim):
        peso = np.prod([w[c[e]][:, e] for e in range(f.ndim)], 0)
        soma = soma + peso * f[tuple((i + np.array(c) - 1).T)]
    return soma
