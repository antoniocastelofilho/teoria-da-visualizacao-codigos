import numpy as np


def auc(s, y):
    """Fração dos pares (positivo, negativo) que a nota s
    põe na ordem certa. Um empate vale meio par."""
    d = s[y == 1][:, None] - s[y == 0]
    return ((d > 0) + 0.5 * (d == 0)).mean()
