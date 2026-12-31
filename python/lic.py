import numpy as np


def lic(V, ruido, m, h=.5):
    """Média do ruído ao longo da linha de cada pixel,
    com m passos de h pixels para cada lado."""
    n = np.array(ruido.shape)
    s = np.linalg.norm(V, axis=-1, keepdims=True)
    U = V / (s + 1e-12)
    centro = np.stack(np.indices(n), -1) + .5
    pega = lambda A, x: A[tuple(np.moveaxis(
        np.clip(x.astype(int), 0, n - 1), -1, 0))]
    soma = pega(ruido, centro)
    for lado in (h, -h):
        x = centro
        for _ in range(m):
            meio = x + lado / 2 * pega(U, x)
            x = x + lado * pega(U, meio)
            soma = soma + pega(ruido, x)
    return soma / (2 * m + 1)
