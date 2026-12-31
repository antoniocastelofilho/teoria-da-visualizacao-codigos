import numpy as np


def espectrograma(x, m, passo):
    """Energia de cada frequência em janelas de Hann com
    m amostras. Linhas: frequências; colunas: tempos."""
    j = np.hanning(m + 1)[:m]
    i = np.arange(0, len(x) - m + 1, passo)
    X = np.array([x[a:a + m] * j for a in i])
    return abs(np.fft.rfft(X, axis=1).T)**2 / (j**2).sum()
