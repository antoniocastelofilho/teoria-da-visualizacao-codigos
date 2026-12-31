import numpy as np
from scipy.ndimage import gaussian_filter


def estrutura(I, s=1., r=6.):
    """Tensor de estrutura da imagem I[i, j]: gradiente na
    escala s e média na escala r."""
    gx = gaussian_filter(I, s, (1, 0))
    gy = gaussian_filter(I, s, (0, 1))
    m = lambda a: gaussian_filter(a, r)
    xy = m(gx * gy)
    return np.stack([np.stack([m(gx * gx), xy], -1),
                     np.stack([xy, m(gy * gy)], -1)], -2)
