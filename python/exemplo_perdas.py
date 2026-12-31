"""Capítulo 14: em que passo a curva B passa a curva A?"""
import numpy as np
from exponencial import exponencial
from movel import movel

# livro
g = np.random.default_rng(1)
t = np.arange(1500)
A = .30 + 2 * np.exp(-t / 80)
B = .25 + 2 * np.exp(-t / 160)
d = B - A
y = d + .15 * g.standard_normal(1500)
S = [exponencial(y, .9), exponencial(y, .99), movel(y, 99)]
for s in [d] + S:
    print(np.flatnonzero(s > 0).max() + 1)
# fim
