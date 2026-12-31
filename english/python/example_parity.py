"""Chapter 16: a target that no single column explains."""
import numpy as np
from itertools import combinations

# book
g = np.random.default_rng(1)
X = g.integers(0, 2, (4000, 4))
y = X.sum(1) % 2
for k in 1, 2, 3, 4:
    accuracy = []
    for c in combinations(range(4), k):
        group = X[:, c] @ 2 ** np.arange(k)
        n = np.bincount(group)
        p = np.bincount(group, y) / n
        correct = n * np.maximum(p, 1 - p)
        accuracy.append(correct.sum() / 4000)
    print(k, round(max(accuracy), 2))
# end
