import numpy as np
from cielab import cielab


def uniformiza(cores, n=256):
    """Percorre a mesma curva de cores com velocidade
    constante em CIELAB."""
    passo = np.diff(cielab(cores), axis=0)
    s = np.r_[0, np.linalg.norm(passo, axis=1).cumsum()]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, c)
                     for c in cores.T], 1)
