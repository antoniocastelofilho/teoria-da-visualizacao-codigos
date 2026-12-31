import numpy as np


def tfidf(C):
    """C[i, j] é a contagem da palavra j no texto i.
    Devolve vetores de norma 1, com peso nas raras."""
    df = (C > 0).sum(0)
    X = np.log1p(C) * np.log(len(C) / np.maximum(df, 1))
    return X / np.linalg.norm(X, axis=1, keepdims=True)
