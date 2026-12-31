"""Contour tree of a field on a graph, from the package of the Scientific Visualization book."""
import numpy as np


def adjacency(ar, n):
    """Edges in compact form: the neighbors of i are nbrs[start[i]:start[i+1]]."""
    a = np.vstack([ar, ar[:, ::-1]])
    a = a[np.argsort(a[:, 0], kind="stable")]
    return np.r_[0, np.cumsum(np.bincount(a[:, 0], minlength=n))].tolist(), a[:, 1].tolist()


def join_tree(f, start, nbrs):
    """Sweeps f from the highest to the lowest value, with union-find. Returns the augmented tree
    (parent of each vertex, or -1) and the pairs (maximum, saddle) where two superlevel components merge."""
    n = len(f)
    order = np.lexsort((np.arange(n), f))[::-1].tolist()           # ties broken by index
    pos = [0] * n
    for k, i in enumerate(order):
        pos[i] = k
    uf, end, top = list(range(n)), list(range(n)), list(range(n))
    parent, pairs = [-1] * n, []
    def root(i):
        while uf[i] != i:
            uf[i] = uf[uf[i]]; i = uf[i]
        return i
    for k, i in enumerate(order):
        for j in nbrs[start[i]:start[i+1]]:
            if pos[j] > k:
                continue
            a, b = root(i), root(j)
            if a == b:
                continue
            parent[end[b]] = i                                     # component b ends at i
            if top[a] != i:                                        # i already belonged to another one: a saddle
                new, old = (top[a], top[b]) if pos[top[a]] > pos[top[b]] else (top[b], top[a])
                pairs.append((new, i)); top[b] = old               # the lower maximum dies
            uf[a] = b; end[b] = i
    pairs.append((order[0], order[-1]))
    return parent, pairs


def contour_tree(f, ar):
    """Contour tree (Carr, Snoeyink and Axen): arcs (upper node, lower node)."""
    f = np.asarray(f, float).ravel(); n = len(f)
    start, nbrs = adjacency(ar, n)
    J = join_tree(f, start, nbrs)[0]                               # joins superlevel sets; parents below
    S = join_tree(-f[::-1], *adjacency(n - 1 - ar, n))[0]          # joins sublevel sets, with consistent ties
    S = [n - 1 - p if p >= 0 else -1 for p in S[::-1]]
    fJ, fS = [set() for _ in f], [set() for _ in f]
    for i in range(n):
        if J[i] >= 0: fJ[J[i]].add(i)
        if S[i] >= 0: fS[S[i]].add(i)
    queue = [i for i in range(n) if len(fJ[i]) + len(fS[i]) == 1]
    arcs = []
    def detach(i, P, F):                                           # removes i and links its children to its parent
        p = P[i]
        if p >= 0:
            F[p].discard(i)
        for c in F[i]:
            P[c] = p
            if p >= 0: F[p].add(c)
        F[i] = set(); P[i] = -1
    while len(arcs) < n - 1:
        i = queue.pop()
        if len(fJ[i]) + len(fS[i]) != 1:
            continue
        up = not fJ[i]                                             # upper leaf: a maximum
        p = J[i] if up else S[i]
        arcs.append((i, p) if up else (p, i))
        detach(i, J, fJ); detach(i, S, fS)
        if len(fJ[p]) + len(fS[p]) == 1:
            queue.append(p)
    return prune_regular(arcs, n)


def prune_regular(arcs, n):
    """Removes the regular nodes (one arc above and one below)."""
    up, down = [[] for _ in range(n)], [[] for _ in range(n)]
    for a, b in arcs:
        down[a].append(b); up[b].append(a)
    critical = [len(up[i]) != 1 or len(down[i]) != 1 for i in range(n)]
    out = []
    for a in range(n):
        if critical[a]:
            for b in down[a]:
                while not critical[b]:
                    b = down[b][0]
                out.append((a, b))
    return out
