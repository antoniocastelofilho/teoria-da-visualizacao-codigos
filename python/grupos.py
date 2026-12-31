# Agrupamento pelos máximos persistentes.


def grupos(f, viz, tau):
    """Grupo de cada vértice: os máximos de f com
    persistência menor que tau são absorvidos."""
    dono = {}

    def raiz(i):
        while dono[i] != i:
            dono[i] = i = dono[dono[i]]
        return i

    def ordem(i):
        return -f[i], i

    for i in sorted(range(len(f)), key=ordem):
        antes = [j for j in viz[i] if j in dono]
        alto = min(antes, key=ordem, default=i)
        dono[i] = raiz(alto) if antes else i
        for m in {raiz(j) for j in antes}:
            a, b = sorted((m, raiz(i)), key=ordem)
            if a != b and f[b] - f[i] < tau:
                dono[b] = a
    return [raiz(i) for i in range(len(f))]
