import numpy as np


def rotulos(P, w, h):
    """Rótulos w por h com um canto em cada ponto. Aceita,
    da esquerda para a direita, os que não se sobrepõem."""
    cand = [(x + dx * w, y + dy * h, i)
            for i, (x, y) in enumerate(P)
            for dx in (0, -1) for dy in (0, -1)]
    postos = {}
    for x, y, i in sorted(cand):
        if i not in postos and all(
                abs(x - u) > w or abs(y - v) > h
                for u, v in postos.values()):
            postos[i] = x, y
    return postos
