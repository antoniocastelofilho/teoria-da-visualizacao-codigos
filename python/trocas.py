import numpy as np


def trocas(x, y):
    """Pares de itens cujas linhas se cruzam entre dois
    eixos paralelos: a ordem em x é a contrária em y."""
    a = np.sign(x[:, None] - x) * np.sign(y[:, None] - y)
    return int((a < 0).sum()) // 2
