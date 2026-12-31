"""Árvore de contorno de um campo em um grafo, do pacote do livro de Visualização Científica."""
import numpy as np


def lista(ar, n):
    """Arestas em formato compacto: os vizinhos de i são viz[ini[i]:ini[i+1]]."""
    a = np.vstack([ar, ar[:, ::-1]])
    a = a[np.argsort(a[:, 0], kind="stable")]
    return np.r_[0, np.cumsum(np.bincount(a[:, 0], minlength=n))].tolist(), a[:, 1].tolist()


def juncao(f, ini, viz):
    """Varre f do maior ao menor valor, com union-find. Devolve a árvore aumentada (pai de cada
    vértice, ou -1) e os pares (máximo, sela) em que duas componentes de superníveis se unem."""
    n = len(f)
    ordem = np.lexsort((np.arange(n), f))[::-1].tolist()           # empates pelo índice
    pos = [0] * n
    for k, i in enumerate(ordem):
        pos[i] = k
    uf, fim, topo = list(range(n)), list(range(n)), list(range(n))
    pai, pares = [-1] * n, []
    def raiz(i):
        while uf[i] != i:
            uf[i] = uf[uf[i]]; i = uf[i]
        return i
    for k, i in enumerate(ordem):
        for j in viz[ini[i]:ini[i+1]]:
            if pos[j] > k:
                continue
            a, b = raiz(i), raiz(j)
            if a == b:
                continue
            pai[fim[b]] = i                                        # a componente b termina em i
            if topo[a] != i:                                       # i já pertencia a outra: é sela
                novo, velho = (topo[a], topo[b]) if pos[topo[a]] > pos[topo[b]] else (topo[b], topo[a])
                pares.append((novo, i)); topo[b] = velho           # morre o máximo mais baixo
            uf[a] = b; fim[b] = i
    pares.append((ordem[0], ordem[-1]))
    return pai, pares


def arvore_contorno(f, ar):
    """Árvore de contorno (Carr, Snoeyink e Axen): arcos (nó de cima, nó de baixo)."""
    f = np.asarray(f, float).ravel(); n = len(f)
    ini, viz = lista(ar, n)
    J = juncao(f, ini, viz)[0]                                     # une superníveis; pais abaixo
    S = juncao(-f[::-1], *lista(n - 1 - ar, n))[0]                 # une subníveis, com empates coerentes
    S = [n - 1 - p if p >= 0 else -1 for p in S[::-1]]
    fJ, fS = [set() for _ in f], [set() for _ in f]
    for i in range(n):
        if J[i] >= 0: fJ[J[i]].add(i)
        if S[i] >= 0: fS[S[i]].add(i)
    fila = [i for i in range(n) if len(fJ[i]) + len(fS[i]) == 1]
    arcos = []
    def tira(i, P, F):                                             # retira i e liga seus filhos ao pai
        p = P[i]
        if p >= 0:
            F[p].discard(i)
        for c in F[i]:
            P[c] = p
            if p >= 0: F[p].add(c)
        F[i] = set(); P[i] = -1
    while len(arcos) < n - 1:
        i = fila.pop()
        if len(fJ[i]) + len(fS[i]) != 1:
            continue
        cima = not fJ[i]                                           # folha superior: máximo
        p = J[i] if cima else S[i]
        arcos.append((i, p) if cima else (p, i))
        tira(i, J, fJ); tira(i, S, fS)
        if len(fJ[p]) + len(fS[p]) == 1:
            fila.append(p)
    return reduz(arcos, n)


def reduz(arcos, n):
    """Elimina os nós regulares (um arco acima e um abaixo)."""
    cima, baixo = [[] for _ in range(n)], [[] for _ in range(n)]
    for a, b in arcos:
        baixo[a].append(b); cima[b].append(a)
    critico = [len(cima[i]) != 1 or len(baixo[i]) != 1 for i in range(n)]
    saida = []
    for a in range(n):
        if critico[a]:
            for b in baixo[a]:
                while not critico[b]:
                    b = baixo[b][0]
                saida.append((a, b))
    return saida
