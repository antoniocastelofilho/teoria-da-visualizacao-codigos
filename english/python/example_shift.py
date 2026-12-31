"""Chapter 13: does the new column follow the old one?"""
import numpy as np
from quantile_distance import quantile_distance

# book
g = np.random.default_rng(1)
before = g.standard_normal(2000)
now = 1.3 * g.standard_normal(2000)
W = quantile_distance(before, now)

pooled = np.concatenate([before, now])
null = []
for _ in range(500):
    z = g.permutation(pooled)
    null.append(quantile_distance(z[:2000], z[2000:]))
print(W.round(3), np.quantile(null, .95).round(3))
# end
