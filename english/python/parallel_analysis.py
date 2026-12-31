import numpy as np


def parallel_analysis(X, reps=20, q=.95, seed=0):
    """Variances the components would have if the columns
    were unrelated: each column is shuffled."""
    g = np.random.default_rng(seed)
    X = X - X.mean(0)
    s = [np.linalg.svd(g.permuted(X, axis=0),
                       compute_uv=False)
         for _ in range(reps)]
    return np.quantile(s, q, axis=0)**2 / (len(X) - 1)
