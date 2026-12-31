"""Capítulo 16: um alvo que nenhuma coluna sozinha explica."""
import numpy as np
from itertools import combinations

# livro
g = np.random.default_rng(1)
X = g.integers(0, 2, (4000, 4))
y = X.sum(1) % 2
for k in 1, 2, 3, 4:
    acerto = []
    for c in combinations(range(4), k):
        grupo = X[:, c] @ 2 ** np.arange(k)
        n = np.bincount(grupo)
        p = np.bincount(grupo, y) / n
        certos = n * np.maximum(p, 1 - p)
        acerto.append(certos.sum() / 4000)
    print(k, round(max(acerto), 2))
# fim
