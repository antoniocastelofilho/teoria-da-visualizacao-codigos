"""Capítulo 13: a coluna nova veio da distribuição antiga?"""
import numpy as np
from distancia_quantis import distancia_quantis

# livro
g = np.random.default_rng(1)
antes = g.standard_normal(2000)
agora = 1.3 * g.standard_normal(2000)
W = distancia_quantis(antes, agora)

tudo = np.concatenate([antes, agora])
acaso = []
for _ in range(500):
    z = g.permutation(tudo)
    acaso.append(distancia_quantis(z[:2000], z[2000:]))
print(W.round(3), np.quantile(acaso, .95).round(3))
# fim
