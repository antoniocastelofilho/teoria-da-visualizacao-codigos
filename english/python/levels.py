import numpy as np


def coarsen(f):
    """Mean over blocks of side 2, in any dimension."""
    f = f[tuple(slice(0, n // 2 * 2) for n in f.shape)]
    sides = [m for n in f.shape for m in (n // 2, 2)]
    axes = tuple(range(1, 2 * f.ndim, 2))
    return f.reshape(sides).mean(axes)


def levels(f):
    """The field and all its reductions."""
    out = [np.asarray(f, float)]
    while min(out[-1].shape) > 1:
        out.append(coarsen(out[-1]))
    return out
