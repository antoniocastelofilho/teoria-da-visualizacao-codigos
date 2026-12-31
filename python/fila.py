import numpy as np


def fila(x, y, m, g):
    """Fila de m gráficos: os dados em um lugar sorteado
    e, nos outros, y com a ordem embaralhada."""
    lugar = g.integers(m)
    Y = [y if k == lugar else g.permutation(y)
         for k in range(m)]
    return [(x, v) for v in Y], lugar
