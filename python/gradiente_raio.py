import numpy as np


def gradiente_raio(tau, cor, passo, fundo=0.):
    """Luz L de um raio e as suas derivadas em relação
    à cor e à extinção de cada trecho."""
    t = np.exp(-tau * passo)
    T = np.r_[1, np.cumprod(t)]        # transparência até k
    atras = np.r_[np.zeros(len(tau)), fundo]
    for k in range(len(tau))[::-1]:    # luz que chega a k
        atras[k] = (1 - t[k]) * cor[k] + t[k] * atras[k + 1]
    dcor = T[:-1] * (1 - t)
    dtau = T[1:] * passo * (cor - atras[1:])
    return atras[0], dcor, dtau
