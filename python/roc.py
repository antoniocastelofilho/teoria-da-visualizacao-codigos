import numpy as np


def roc(s, y):
    """Taxas de falsos e de verdadeiros positivos para
    cada limiar, do mais alto ao mais baixo."""
    o = np.argsort(-s, kind="stable")
    s, y = s[o], y[o]
    fim = np.append(np.diff(s) != 0, True)
    f, v = np.cumsum(1 - y)[fim], np.cumsum(y)[fim]
    return np.r_[0, f / f[-1]], np.r_[0, v / v[-1]]
