import numpy as np


def permutacao(d, B, g):
    """Valor-p das diferenças d entre duas condições na
    mesma pessoa: troca ao acaso o sinal de cada uma."""
    s = g.choice([-1, 1], size=(B, len(d)))
    t = abs((s * d).mean(1))
    return (1 + (t >= abs(d.mean()) - 1e-12).sum()) / (1 + B)
