import numpy as np


def spectrogram(x, m, step):
    """Energy of each frequency in Hann windows with
    m samples. Rows: frequencies; columns: times."""
    j = np.hanning(m + 1)[:m]
    i = np.arange(0, len(x) - m + 1, step)
    X = np.array([x[a:a + m] * j for a in i])
    return abs(np.fft.rfft(X, axis=1).T)**2 / (j**2).sum()
