import numpy as np


def falta(x, y, grupos=10):
    """Média de y com itens que faltam (nan), pelos que
    restam e com correção por grupos da coluna x."""
    visto = ~np.isnan(y)
    q = np.quantile(x, np.linspace(0, 1, grupos + 1)[1:-1])
    k = np.searchsorted(q, x)
    n = np.bincount(k, minlength=grupos)
    m = np.bincount(k[visto], y[visto], grupos)
    m = m / np.bincount(k[visto], minlength=grupos)
    return y[visto].mean(), (n * m).sum() / len(x)
