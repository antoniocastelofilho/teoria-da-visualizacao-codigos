# Layered drawing of trees (Reingold and Tilford).


def layered_tree(children, v=0):
    """Positions (x, level). children[v] is a list."""
    shift = {v: 0.}

    def contours(v):
        E, D, pos = [], [], []
        for e, d in map(contours, children[v]):
            p = max((a - b for a, b in zip(D, e)),
                    default=-1.) + 1
            pos.append(p)
            E += [p + a for a in e[len(E):]]
            D = [p + a for a in d] + D[len(d):]
        m = (pos[0] + pos[-1]) / 2 if pos else 0.
        for f, p in zip(children[v], pos):
            shift[f] = p - m
        return ([0.] + [a - m for a in E],
                [0.] + [a - m for a in D])

    def place(v, x, y):
        x += shift[v]
        P[v] = x, y
        for f in children[v]:
            place(f, x, y + 1)

    P = {}
    contours(v)
    place(v, 0., 0)
    return P
