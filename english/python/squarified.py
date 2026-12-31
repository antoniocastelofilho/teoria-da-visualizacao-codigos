import numpy as np


def squarified(a, x, y, w, h):
    """Squarified treemap (Bruls, Huizing and van Wijk). Values a in decreasing
    order: fills rows while the worst aspect ratio improves."""
    a, out = np.asarray(a, float) * w * h / np.sum(a), []

    def worst(f, side):
        s = f.sum()
        return max(side**2 * f.max() / s**2, s**2 / side**2 / f.min())

    while len(a):
        side, k = min(w, h), 1
        while k < len(a) and worst(a[:k + 1], side) <= worst(a[:k], side):
            k += 1
        e, p = a[:k].sum() / side, 0.
        for c in a[:k] / e:
            out.append((x, y + p, e, c) if w >= h else (x + p, y, c, e))
            p += c
        x, y, w, h = (x + e, y, w - e, h) if w >= h else (x, y + e, w, h - e)
        a = a[k:]
    return out


def slices(a, x, y, w, h):
    """Slices parallel to the shorter side."""
    s = np.r_[0, np.cumsum(a)] / np.sum(a)
    if w >= h:
        return [(x + w * p, y, w * (q - p), h) for p, q in zip(s, s[1:])]
    return [(x, y + h * p, w, h * (q - p)) for p, q in zip(s, s[1:])]
