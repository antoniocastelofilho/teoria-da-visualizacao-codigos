"""Chapter 14: at which step does curve B overtake A?"""
import numpy as np
from exponential import exponential
from moving_average import moving_average

# book
g = np.random.default_rng(1)
t = np.arange(1500)
A = .30 + 2 * np.exp(-t / 80)
B = .25 + 2 * np.exp(-t / 160)
d = B - A
y = d + .15 * g.standard_normal(1500)
S = [exponential(y, .9), exponential(y, .99),
     moving_average(y, 99)]
for s in [d] + S:
    print(np.flatnonzero(s > 0).max() + 1)
# end
