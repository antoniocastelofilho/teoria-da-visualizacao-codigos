import numpy as np


def tfidf(C):
    """C[i, j] is the count of word j in text i.
    Returns vectors of norm 1, with weight on rare words."""
    df = (C > 0).sum(0)
    X = np.log1p(C) * np.log(len(C) / np.maximum(df, 1))
    return X / np.linalg.norm(X, axis=1, keepdims=True)
