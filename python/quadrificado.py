import numpy as np


def quadrificado(a, x, y, w, h):
    """Treemap quadrificado (Bruls, Huizing e van Wijk). Valores a em ordem
    decrescente: enche fileiras enquanto a pior razão melhora."""
    a, saida = np.asarray(a, float) * w * h / np.sum(a), []

    def pior(f, lado):
        s = f.sum()
        return max(lado**2 * f.max() / s**2, s**2 / lado**2 / f.min())

    while len(a):
        lado, k = min(w, h), 1
        while k < len(a) and pior(a[:k + 1], lado) <= pior(a[:k], lado):
            k += 1
        e, p = a[:k].sum() / lado, 0.
        for c in a[:k] / e:
            saida.append((x, y + p, e, c) if w >= h else (x + p, y, c, e))
            p += c
        x, y, w, h = (x + e, y, w - e, h) if w >= h else (x, y + e, w, h - e)
        a = a[k:]
    return saida


def fatias(a, x, y, w, h):
    """Fatias paralelas ao lado menor."""
    s = np.r_[0, np.cumsum(a)] / np.sum(a)
    if w >= h:
        return [(x + w * p, y, w * (q - p), h) for p, q in zip(s, s[1:])]
    return [(x, y + h * p, w, h * (q - p)) for p, q in zip(s, s[1:])]
