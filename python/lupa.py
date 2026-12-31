import numpy as np


def lupa(X, foco, M):
    """Olho de peixe no disco de raio 1 em torno do foco:
    amplia M vezes no centro e deixa a borda no lugar."""
    u = X - foco
    r = np.linalg.norm(u, axis=-1, keepdims=True)
    g = M / (1 + (M - 1) * r)
    return foco + u * np.where(r < 1, g, 1)
