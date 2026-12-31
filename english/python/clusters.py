# Clustering by persistent maxima.


def clusters(f, nbrs, tau):
    """Cluster of each vertex: the maxima of f with
    persistence below tau are absorbed."""
    owner = {}

    def root(i):
        while owner[i] != i:
            owner[i] = i = owner[owner[i]]
        return i

    def order(i):
        return -f[i], i

    for i in sorted(range(len(f)), key=order):
        earlier = [j for j in nbrs[i] if j in owner]
        highest = min(earlier, key=order, default=i)
        owner[i] = root(highest) if earlier else i
        for m in {root(j) for j in earlier}:
            a, b = sorted((m, root(i)), key=order)
            if a != b and f[b] - f[i] < tau:
                owner[b] = a
    return [root(i) for i in range(len(f))]
