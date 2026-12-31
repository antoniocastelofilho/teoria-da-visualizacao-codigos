import numpy as np


def seed_streamlines(v, a, b, d, step=None, attempts=1500, seed=0):
    """Streamlines in the box [a, b], with distance of at least d
    between seeds and lines and at least d / 2 between lines."""
    a, b, step = np.array(a, float), np.array(b, float), step or d / 6
    g, drawn, lines = np.random.default_rng(seed), np.empty((0, 2)), []

    def direction(x):
        u = v(x[None])[0]
        return u / max(np.linalg.norm(u), 1e-12)

    def far(x, r):
        return not len(drawn) or ((drawn - x)**2).sum(1).min() >= r * r

    for x0 in a + (b - a) * g.random((attempts, 2)):
        if not far(x0, d):
            continue
        parts = []
        for side in (step, -step):
            x, P = x0, []
            while len(P) < 3000:
                x = x + side * direction(x + side / 2 * direction(x))
                returned = len(P) > 12 and ((np.array(P[:-8]) - x)**2).sum(1).min() < (d / 4)**2
                if (x < a).any() or (x > b).any() or not far(x, d / 2) or returned:
                    break
                P.append(x)
            parts.append(P)
        L = np.array(parts[1][::-1] + [x0] + parts[0])
        if len(L) * step > 2 * d:
            lines.append(L)
            drawn = np.vstack([drawn, L])
    return lines
