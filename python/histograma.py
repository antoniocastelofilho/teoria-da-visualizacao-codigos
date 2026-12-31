import numpy as np


def histograma(x, h, origem=0.0):
    """Densidade estimada por classes de largura h, com uma
    borda na origem. Devolve as bordas e as alturas."""
    a = np.floor((x.min() - origem) / h)
    b = np.floor((x.max() - origem) / h) + 1
    j = (np.floor((x - origem) / h) - a).astype(int)
    c = np.bincount(j, minlength=int(b - a))
    bordas = origem + h * np.arange(a, b + 1)
    return bordas, c / (len(x) * h)
