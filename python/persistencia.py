# Persistência dos máximos de uma função em um grafo.


def persistencia(f, viz):
    """Pares (máximo, sela) de f nos vértices de um grafo.
    viz[i] lista os vizinhos de i."""
    dono, pares = {}, []

    def raiz(i):
        while dono[i] != i:
            dono[i] = i = dono[dono[i]]
        return i

    def ordem(i):
        return -f[i], i

    for i in sorted(range(len(f)), key=ordem):
        R = {raiz(j) for j in viz[i] if j in dono}
        velho = min(R, key=ordem, default=i)
        dono[i] = velho
        for m in R - {velho}:
            pares.append((m, i))
            dono[m] = velho
    return pares
