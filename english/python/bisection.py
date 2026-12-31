import numpy as np


def bisection(a, x, y, w, h):
    """Splits the rectangle into parts whose areas are
    proportional to the values a, in decreasing order."""
    if len(a) == 1:
        return [(x, y, w, h)]
    s = np.cumsum(a) / np.sum(a)
    k = 1 + np.argmax(s >= 1 / 3)
    t = s[k - 1]
    u = 1 - t
    if w >= h:
        return (bisection(a[:k], x, y, t * w, h)
                + bisection(a[k:], x + t * w, y, u * w, h))
    return (bisection(a[:k], x, y, w, t * h)
            + bisection(a[k:], x, y + t * h, w, u * h))
