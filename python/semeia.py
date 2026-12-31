import numpy as np


def semeia(v, a, b, d, passo=None, tentativas=1500, semente=0):
    """Linhas de corrente na caixa [a, b], com distância pelo menos d
    entre sementes e linhas e pelo menos d / 2 entre linhas."""
    a, b, passo = np.array(a, float), np.array(b, float), passo or d / 6
    g, feitos, linhas = np.random.default_rng(semente), np.empty((0, 2)), []

    def direcao(x):
        u = v(x[None])[0]
        return u / max(np.linalg.norm(u), 1e-12)

    def longe(x, r):
        return not len(feitos) or ((feitos - x)**2).sum(1).min() >= r * r

    for x0 in a + (b - a) * g.random((tentativas, 2)):
        if not longe(x0, d):
            continue
        partes = []
        for lado in (passo, -passo):
            x, P = x0, []
            while len(P) < 3000:
                x = x + lado * direcao(x + lado / 2 * direcao(x))
                voltou = len(P) > 12 and ((np.array(P[:-8]) - x)**2).sum(1).min() < (d / 4)**2
                if (x < a).any() or (x > b).any() or not longe(x, d / 2) or voltou:
                    break
                P.append(x)
            partes.append(P)
        L = np.array(partes[1][::-1] + [x0] + partes[0])
        if len(L) * passo > 2 * d:
            linhas.append(L)
            feitos = np.vstack([feitos, L])
    return linhas
