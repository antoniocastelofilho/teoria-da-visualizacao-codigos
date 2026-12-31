import numpy as np


def ray_gradient(tau, color, step, background=0.):
    """Light L of a ray and its derivatives with respect to
    the color and the extinction of each segment."""
    t = np.exp(-tau * step)
    T = np.r_[1, np.cumprod(t)]        # transparency to k
    rear = np.r_[np.zeros(len(tau)), background]
    for k in range(len(tau))[::-1]:    # light reaching k
        rear[k] = (1 - t[k]) * color[k] + t[k] * rear[k + 1]
    dcolor = T[:-1] * (1 - t)
    dtau = T[1:] * step * (color - rear[1:])
    return rear[0], dcolor, dtau
