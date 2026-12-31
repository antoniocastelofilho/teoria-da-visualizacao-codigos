import numpy as np


def zbuffer(q, z, T, W, H):
    """Visible triangle and depth at each pixel.
    q: position of the vertices, in pixels."""
    depth = np.full((H, W), np.inf)
    who = np.full((H, W), -1)
# book
    for k, t in enumerate(T):
        lo = np.maximum(q[t].min(0), 0).astype(int)
        hi = np.minimum(q[t].max(0) + 1, (W, H)).astype(int)
        A = np.vstack([q[t].T, np.ones(3)])
        if (hi <= lo).any() or abs(np.linalg.det(A)) < 1e-9:
            continue
        x, y = np.meshgrid(*map(np.arange, lo, hi))
        c = np.stack([x + .5, y + .5, np.ones(x.shape)])
        b = np.tensordot(np.linalg.inv(A), c, 1)
        zp = 1 / np.tensordot(1 / z[t], b, 1)
        where = np.s_[lo[1]:hi[1], lo[0]:hi[0]]
        ok = (b >= 0).all(0) & (zp < depth[where])
        depth[where][ok] = zp[ok]
        who[where][ok] = k
# end
    return who, depth
