import numpy as np


def compoe(cores, alfas):
    """Compõe camadas, da frente para trás.
    Devolve a cor associada e a opacidade."""
    C, A = np.zeros(3), 0.
    for c, a in zip(cores, alfas):
        C = C + (1 - A) * a * np.asarray(c)
        A = A + (1 - A) * a
    return C, A
