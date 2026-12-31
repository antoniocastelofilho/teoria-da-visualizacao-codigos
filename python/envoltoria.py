"""Envoltória convexa superior de uma curva ROC."""

def envoltoria(f, v):
    """Índices dos pontos da curva na envoltória convexa superior."""
    h = []
    for i in range(len(f)):
        while len(h) > 1 and ((f[h[-1]] - f[h[-2]]) * (v[i] - v[h[-2]])
                              >= (v[h[-1]] - v[h[-2]]) * (f[i] - f[h[-2]])):
            h.pop()
        h.append(i)
    return h
