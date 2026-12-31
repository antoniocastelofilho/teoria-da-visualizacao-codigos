import numpy as np


CANTO = np.array([[k & 1, k >> 1 & 1, k >> 2 & 1]
                  for k in range(8)])
FACES = [(0, 4, 6, 2), (1, 3, 7, 5), (0, 1, 5, 4),
         (2, 6, 7, 3), (0, 2, 3, 1), (4, 5, 7, 6)]


# livro
def segmentos_das_faces(caso):
    """Liga cada entrada a uma saída, face a face. O bit k
    de caso é o sinal do canto k."""
    prox = {}
    for F in FACES:            # anti-horário, de fora
        s = [caso >> k & 1 for k in F]
        lado = [tuple(sorted((F[i], F[(i+1) % 4])))
                for i in range(4)]
        for i in range(4):
            j = (i + 1) % 4
            if not s[i] and s[j]:    # da entrada à saída
                while s[(j + 1) % 4]:
                    j = (j + 1) % 4
                prox[lado[i]] = lado[j]
    return prox
# fim


def lacos(caso):
    """Ciclos de arestas do cubo, seguindo os segmentos."""
    prox = segmentos_das_faces(caso)
    ciclos = []
    while prox:
        a, b = prox.popitem()
        ciclo = [a]
        while b != a:
            ciclo.append(b)
            b = prox.pop(b)
        ciclos.append(ciclo)
    return ciclos
