# Persistence of the maxima of a function on a graph.


def persistence(f, nbrs):
    """Pairs (maximum, saddle) of f on the vertices of a
    graph. nbrs[i] lists the neighbors of i."""
    owner, pairs = {}, []

    def root(i):
        while owner[i] != i:
            owner[i] = i = owner[owner[i]]
        return i

    def order(i):
        return -f[i], i

    for i in sorted(range(len(f)), key=order):
        R = {root(j) for j in nbrs[i] if j in owner}
        old = min(R, key=order, default=i)
        owner[i] = old
        for m in R - {old}:
            pairs.append((m, i))
            owner[m] = old
    return pairs
