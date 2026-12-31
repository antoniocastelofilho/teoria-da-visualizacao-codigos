import numpy as np


# livro
def ligacoes(g, decide=True):
    """Pares (saída, entrada) de lados da célula a ligar."""
    s = g > 0
    corte = [i for i in range(4) if s[i] != s[(i + 1) % 4]]
    sela = g[0] * g[2] - g[1] * g[3]
    D = g[0] + g[2] - g[1] - g[3]
    une = len(corte) == 4 and decide and sela * D > 0
    pares = []
    for i in corte:
        if not s[i]:             # i é uma entrada
            j = (i + (-1 if une else 1)) % 4
            if j not in corte:
                j = next(k for k in corte if k != i)
            pares.append((j, i))
    return pares
# fim


def marching_squares(f, c, decide=True):
    """Segmentos da isolinha f = c na grade de passo 1,
    com os valores maiores à esquerda."""
    canto = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])

    def ponto(v, g, i):
        # mesma ordem nas duas células vizinhas
        j = (i + 1) % 4
        a, b = (i, j) if i < 2 else (j, i)
        return v[a] + g[a] / (g[a] - g[b]) * (v[b] - v[a])

    S = []
    for cel in np.ndindex(f.shape[0] - 1, f.shape[1] - 1):
        v = cel + canto
        g = f[v[:, 0], v[:, 1]] - c
        S += [(ponto(v, g, j), ponto(v, g, i))
              for j, i in ligacoes(g, decide)]
    return np.array(S).reshape(-1, 2, 2)
