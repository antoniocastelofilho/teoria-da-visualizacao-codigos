import numpy as np
from scipy.ndimage import gaussian_filter


def structure_tensor(I, s=1., r=6.):
    """Structure tensor of the image I[i, j]: gradient at
    scale s and mean at scale r."""
    gx = gaussian_filter(I, s, (1, 0))
    gy = gaussian_filter(I, s, (0, 1))
    m = lambda a: gaussian_filter(a, r)
    xy = m(gx * gy)
    return np.stack([np.stack([m(gx * gx), xy], -1),
                     np.stack([xy, m(gy * gy)], -1)], -2)
