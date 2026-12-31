import numpy as np


def paleta(candidatas, n, inicio):
    """Escolhe n pontos, cada um o mais distante possível
    dos já escolhidos. Devolve os índices e a menor
    distância entre eles."""
    fora = lambda k: np.linalg.norm(
        candidatas - candidatas[k], axis=1)
    escolha, d, menor = [inicio], fora(inicio), np.inf
    while len(escolha) < n:
        k = d.argmax()
        menor = min(menor, d[k])
        escolha.append(k)
        d = np.minimum(d, fora(k))
    return escolha, menor
