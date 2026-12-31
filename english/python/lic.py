import numpy as np


def lic(V, noise, m, h=.5):
    """Mean of the noise along the line through each pixel,
    with m steps of h pixels to each side."""
    n = np.array(noise.shape)
    s = np.linalg.norm(V, axis=-1, keepdims=True)
    U = V / (s + 1e-12)
    center = np.stack(np.indices(n), -1) + .5
    pick = lambda A, x: A[tuple(np.moveaxis(
        np.clip(x.astype(int), 0, n - 1), -1, 0))]
    total = pick(noise, center)
    for side in (h, -h):
        x = center
        for _ in range(m):
            mid = x + side / 2 * pick(U, x)
            x = x + side * pick(U, mid)
            total = total + pick(noise, x)
    return total / (2 * m + 1)
