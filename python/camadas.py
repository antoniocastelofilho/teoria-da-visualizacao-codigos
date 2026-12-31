# Desenho de árvores em camadas (Reingold e Tilford).


def camadas(filhos, v=0):
    """Posições (x, nível). filhos[v] lista os filhos."""
    desvio = {v: 0.}

    def contornos(v):
        E, D, pos = [], [], []
        for e, d in map(contornos, filhos[v]):
            p = max((a - b for a, b in zip(D, e)),
                    default=-1.) + 1
            pos.append(p)
            E += [p + a for a in e[len(E):]]
            D = [p + a for a in d] + D[len(d):]
        m = (pos[0] + pos[-1]) / 2 if pos else 0.
        for f, p in zip(filhos[v], pos):
            desvio[f] = p - m
        return ([0.] + [a - m for a in E],
                [0.] + [a - m for a in D])

    def soma(v, x, y):
        x += desvio[v]
        P[v] = x, y
        for f in filhos[v]:
            soma(f, x, y + 1)

    P = {}
    contornos(v)
    soma(v, 0., 0)
    return P
