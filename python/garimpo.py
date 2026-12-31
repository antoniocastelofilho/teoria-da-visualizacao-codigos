"""Procura, em todos os pares de filtros, o subgrupo de maior taxa."""
from itertools import combinations
import numpy as np
from cubo import cubo


def garimpo(K, y, b, minimo):
    """K: classe de cada item (linhas) em cada variável (colunas), de 0 a b - 1.
    y: resposta 0 ou 1. Devolve o maior desvio padronizado da taxa nos subgrupos com
    pelo menos `minimo` itens, o filtro que o dá e o número de filtros vistos."""
    p, melhor, vistos = y.mean(), (-np.inf, None), 0
    i, j = np.triu_indices(b + 1, 1)
    for u, v in combinations(range(K.shape[1]), 2):
        n, a = (cubo(K[q, u], K[q, v], b) for q in (slice(None), y == 1))
        n, a = ((S[j] - S[i])[:, j] - (S[j] - S[i])[:, i] for S in (n, a))
        z = np.where(n >= minimo, (a - n * p) / np.sqrt(np.maximum(n, 1) * p * (1 - p)), -np.inf)
        vistos += int((n >= minimo).sum())
        k = np.unravel_index(z.argmax(), z.shape)
        if z[k] > melhor[0]:
            melhor = z[k], (u, i[k[0]], j[k[0]], v, i[k[1]], j[k[1]])
    return (*melhor, vistos)


def aplica(K, f):
    """Itens que passam no filtro."""
    u, i, j, v, k, l = f
    return (K[:, u] >= i) & (K[:, u] < j) & (K[:, v] >= k) & (K[:, v] < l)
