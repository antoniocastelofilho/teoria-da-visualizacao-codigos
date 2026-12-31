import numpy as np


def multilinear(f, x):
    """Interpola f, de qualquer dimensão, nos pontos x
    (um por linha), em unidades do passo da grade."""
    i = np.clip(x.astype(int), 0, np.array(f.shape) - 2)
    t = x - i                    # posição na célula
    soma = 0
    for canto in np.ndindex((2,) * f.ndim):
        c = np.array(canto)
        peso = np.where(c, t, 1 - t).prod(1)
        soma = soma + peso * f[tuple((i + c).T)]
    return soma
