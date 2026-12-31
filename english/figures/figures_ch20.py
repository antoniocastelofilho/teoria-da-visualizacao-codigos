"""Generates the figures and the numbers in the tables of Chapter 20."""
from figures_base import *
from direction import barycenter, layer_crossings, direction_levels
from matplotlib.collections import LineCollection
from scipy.sparse.csgraph import connected_components, shortest_path
from crossings import crossings
from spectral import spectral
from graph_stress import graph_stress
from figures_ch17 import read
from forces import forces
from tutte import tutte


def edges(A):
    return np.argwhere(np.triu(A))


def draw(a, Y, E, c, ms=4, lw=.8, gray=".6"):
    a.add_collection(LineCollection(Y[E], colors=gray, lw=lw, zorder=1))
    a.scatter(*Y.T, c=c, s=ms**2, zorder=2, lw=0); a.margins(.06); a.set_aspect("equal", "datalim")


def dodecahedron():
    f = (1 + 5**.5) / 2; s = (1, -1); V = [(a, b, c) for a in s for b in s for c in s]
    for a in s:
        for b in s: V += [(0, a / f, b * f), (a / f, b * f, 0), (b * f, 0, a / f)]
    V = np.array(V); return (abs(np.linalg.norm(V[:, None] - V, axis=-1) - 2 / f) < 1e-6) * 1.


def face(A):
    """A cycle of 5 nodes of the dodecahedron."""
    def walk(c):
        if len(c) == 5: return c if A[c[-1], c[0]] else None
        for v in np.flatnonzero(A[c[-1]]):
            if v not in c and (r := walk(c + [v])): return r
    return walk([0])


def fig_four():
    A = dodecahedron(); E = edges(A); g = np.random.default_rng(0); t = 2 * np.pi * g.permutation(20) / 20; Y0 = g.standard_normal((20, 2)); fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.45), layout="constrained")
    for a, n, Y in zip(ax, ("circle", "forces", "spectral", "Tutte"), (np.c_[np.cos(t), np.sin(t)], forces(A, Y0), spectral(A)[1], tutte(A, face(A)))):
        k = crossings(Y, E); print(n, k); draw(a, Y, E, colors[0]); bare(a, f"{n}: {k}")
    save(fig, "net_four")


def linked_groups(p, n, g):
    R = np.triu(g.random((2 * n, 2 * n)) < .5, 1) * 1.; R[:n, n:] = 0; k = g.choice(n * n, int(round(p * n * n)), False); R[k // n, n + k % n] = 1
    return R + R.T


def fig_law():
    n = 40; g = np.random.default_rng(1); ps = 2.**-np.arange(2, 10) * 1.28; L = []; fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained", width_ratios=[1, 1, 1.35]); c = np.repeat([0, 1], n)
    for p in ps:
        A = linked_groups(p, n, g); Y0 = np.c_[4. * c, 0 * c] + g.standard_normal((2 * n, 2)); L.append([np.linalg.norm(Y[:n].mean(0) - Y[n:].mean(0)) for Y in (forces(A, Y0, a) for a in (0, 2))])
    L = np.array(L); print(np.c_[ps, L, 1 / ps, ps**(-1 / 3)].round(3))
    for a, q in zip(ax, (.04, .01)): A = linked_groups(q, n, np.random.default_rng(2)); Y = forces(A, np.c_[4. * c, 0 * c] + g.standard_normal((2 * n, 2))); Y = Y - Y.mean(0); Y = Y @ np.linalg.svd(Y, full_matrices=False)[2].T; draw(a, Y, edges(A), [colors[i] for i in c], 3, .25); bare(a, f"density ${str(q)}$"); a.set_xlim(-4.7, 4.7); print(q, "distance", np.linalg.norm(Y[:n].mean(0) - Y[n:].mean(0)))
    b = ax[2]
    for k, (n_, m, e) in enumerate((("$a=0$", "o", 1), ("$a=2$", "s", 1 / 3))): b.loglog(ps, L[:, k], m, ms=4, color=colors[k], label=n_); b.loglog(ps, ps**-e * (1 if k == 0 else L[-1, 1] * ps[-1]**e), "-", lw=.8, color=colors[k])
    b.set_xlabel("density between the groups"); b.set_ylabel("distance"); b.legend(frameon=False); save(fig, "net_law")


def wines():
    X, r, _ = read("wines"); Z = (X - X.mean(0)) / X.std(0, ddof=1); D = np.linalg.norm(Z[:, None] - Z, axis=-1); A = np.zeros_like(D); A[np.arange(len(D))[:, None], np.argsort(D, 1)[:, 1:6]] = 1
    return np.maximum(A, A.T), np.array([int(k[1]) - 1 for k in r])


def measures(A, Y, y):
    n = len(A); G = shortest_path(A, unweighted=True); d = np.linalg.norm(Y[:, None] - Y, axis=-1); i = np.triu_indices(n, 1); q = d[i] / G[i]; s = q.sum() / (q**2).sum(); np.fill_diagonal(d, np.inf); v = np.argsort(d, 1)[:, :5]
    return crossings(Y, edges(A)), ((s * q - 1)**2).mean()**.5, A[np.arange(n)[:, None], v].mean(), (y[v] == y[:, None]).mean()


def fig_wines():
    A, y = wines(); E = edges(A); n = len(A); g = np.random.default_rng(0); Y0 = g.standard_normal((n, 2)); gr = A.sum(1); q = 25 / 108; pairs = len(E) * (len(E) - 1) / 2 - (gr * (gr - 1) / 2).sum()
    print("n", n, "m", len(E), "degrees", gr.min(), gr.max(), "components", connected_components(A)[0], "m-3n+6", len(E) - 3 * n + 6, "between cultivars", (y[E[:, 0]] != y[E[:, 1]]).sum(), "eigenvalues", spectral(A, 4)[0].round(3), "expected at random", q * pairs)
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.6), layout="constrained"); print("random", np.round(measures(A, g.random((n, 2)), y), 3))
    for a, t, Y in zip(ax, ("forces, $a=2$", "forces, $a=0$", "stress", "spectral"), (forces(A, Y0), forces(A, Y0, 0), graph_stress(A, Y0)[0], spectral(A)[1])): print(t, np.round(measures(A, Y, y), 3)); draw(a, Y, E, [colors[i] for i in y], 2.4, .25); bare(a, t)
    save(fig, "net_wines")


def fig_matrix():
    A, y = wines(); n = len(A); E = edges(A); g = np.random.default_rng(0); lam, U = spectral(A); fig, ax = plt.subplots(1, 2, figsize=(.72 * WIDTH, 2.05), layout="constrained")
    for a, t, o in zip(ax, ("random order", "order of eigenvector $2$"), (g.permutation(n), np.argsort(U[:, 0]))):
        p = np.argsort(o); print(t, "mean distance from an edge to the diagonal", abs(p[E[:, 0]] - p[E[:, 1]]).mean()); i, j = np.nonzero(A[np.ix_(o, o)]); a.scatter(j, i, c=[colors[y[o[u]]] if y[o[u]] == y[o[v]] else ".2" for u, v in zip(i, j)], s=1.6, lw=0, marker="s"); a.set_xlim(-1, n); a.set_ylim(n, -1); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); a.set_title(t)
        for s in a.spines.values(): s.set_visible(True); s.set_linewidth(.6)
    cuts = [(int((A[y == k][:, y != k]).sum()), round(lam[0] * (y == k).sum() * (y != k).sum() / n, 1)) for k in range(3)]; print("cuts and bounds", cuts); save(fig, "net_matrix")


def fig_direction():
    g = np.random.default_rng(4); n = 26; c0 = np.sort(np.r_[np.repeat(np.arange(6), 4), [2, 3]]); A = np.zeros((n, n), bool); r = g.permutation(n)
    for j in range(n):
        if c0[j]:
            q = np.flatnonzero(c0 == c0[j] - 1); k = np.argsort(abs(q % 4 - j % 4) + .9 * g.random(len(q)))[:1 + (g.random() < .6)]; A[q[k], j] = True
    A = A[np.ix_(r, r)]; c = direction_levels(A); B = np.array([0]); C0 = [np.flatnonzero(c == k) for k in range(c.max() + 1)]; C1 = min((barycenter(A[np.ix_(p, p)], c[p], 20) for p in [np.arange(n)] + [g.permutation(n) for _ in range(0)]), key=lambda C: layer_crossings(A, C)); S = (A | A.T).astype(float); print("edges", A.sum(), "layers", c.max() + 1, "jumps", [(c[j] - c[i]) for i, j in zip(*np.nonzero(A)) if c[j] - c[i] != 1], "crossings", layer_crossings(A, C0), layer_crossings(A, C1))
    from scipy.sparse.csgraph import connected_components; print("components", connected_components(S)[0]); Y = [forces(S, g.normal(size=(n, 2)))]
    for C in (C0, C1):
        P = np.zeros((n, 2))
        for k, l in enumerate(C): P[l] = np.c_[np.arange(len(l)) - (len(l) - 1) / 2, np.full(len(l), -k)]
        Y.append(P)
    from crossings import crossings; e = np.argwhere(np.triu(S > 0)); print("crossings with the forces", crossings(Y[0], e))
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 2.1), layout="constrained")
    for a, P, t in zip(ax, Y, ("forces", "layers, file order", "layers, barycenter")):
        for i, j in np.argwhere(A): a.annotate("", P[j], P[i], arrowprops=dict(arrowstyle="-|>", lw=.6, color=".45", shrinkA=2, shrinkB=2.5, mutation_scale=5))
        a.scatter(*P.T, s=14, c=c, cmap="viridis_r", zorder=3, lw=0); bare(a, t); a.margins(.08)
    save(fig, "net_direction")


if __name__ == "__main__":
    F = [fig_four, fig_law, fig_wines, fig_matrix, fig_direction]
    main({f.__name__: f for f in F}, F)
