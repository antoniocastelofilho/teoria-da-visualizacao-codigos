import numpy as np


def random_projection(X, k, seed=0):
    """Random linear projection of the rows of X to R^k. On
    average it preserves the squared distances."""
    g = np.random.default_rng(seed)
    return X @ g.standard_normal((X.shape[1], k)) / np.sqrt(k)
