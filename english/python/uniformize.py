import numpy as np
from cielab import cielab


def uniformize(colors, n=256):
    """Follows the same color curve with constant speed
    in CIELAB."""
    step = np.diff(cielab(colors), axis=0)
    s = np.r_[0, np.linalg.norm(step, axis=1).cumsum()]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, c)
                     for c in colors.T], 1)
