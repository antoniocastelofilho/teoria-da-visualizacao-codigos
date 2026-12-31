import numpy as np

M = np.array([[.4124564, .3575761, .1804375],
              [.2126729, .7151522, .0721750],
              [.0193339, .1191920, .9503041]])


# livro
def cielab(s):
    """Cores sRGB, em [0, 1], para L*, a*, b*."""
    luz = np.where(s <= .04045, s / 12.92,
                   ((s + .055) / 1.055)**2.4)
    t = luz @ M.T / M.sum(1)   # X, Y, Z sobre o branco
    d = 6 / 29
    g = np.where(t > d**3, np.cbrt(t), t / (3*d**2) + 4/29)
    X, Y, Z = np.moveaxis(g, -1, 0)
    return np.stack([116 * Y - 16, 500 * (X - Y),
                     200 * (Y - Z)], -1)
# fim


def srgb(lab):
    """L*, a*, b* para sRGB. Cores fora da gama são cortadas."""
    y = (lab[..., 0] + 16) / 116
    g = np.stack([y + lab[..., 1] / 500, y, y - lab[..., 2] / 200], -1)
    d = 6 / 29
    t = np.where(g > d, g**3, 3 * d**2 * (g - 4 / 29))
    luz = np.clip((t * M.sum(1)) @ np.linalg.inv(M).T, 0, 1)
    return np.where(luz <= .0031308, 12.92 * luz, 1.055 * luz**(1 / 2.4) - .055)


def deuteranopia(s):
    """Simula a falta dos cones M (Machado e outros, 2009)."""
    A = np.array([[.367322, .860646, -.227968],
                  [.280085, .672501, .047413],
                  [-.011820, .042940, .968881]])
    luz = np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055)**2.4)
    luz = np.clip(luz @ A.T, 0, 1)
    return np.where(luz <= .0031308, 12.92 * luz, 1.055 * luz**(1 / 2.4) - .055)
