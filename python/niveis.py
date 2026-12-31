import numpy as np


def reduz(f):
    """Média em blocos de lado 2, em qualquer dimensão."""
    f = f[tuple(slice(0, n // 2 * 2) for n in f.shape)]
    lados = [m for n in f.shape for m in (n // 2, 2)]
    eixos = tuple(range(1, 2 * f.ndim, 2))
    return f.reshape(lados).mean(eixos)


def niveis(f):
    """O campo e todas as suas reduções."""
    saida = [np.asarray(f, float)]
    while min(saida[-1].shape) > 1:
        saida.append(reduz(saida[-1]))
    return saida
