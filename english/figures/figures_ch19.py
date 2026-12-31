"""Generates the figures and the numbers in the tables of Chapter 19."""
from figures_base import *
from scipy.cluster.hierarchy import cophenet, dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from bisection import bisection
from layered_tree import layered_tree
from figures_ch17 import read
from squarified import slices, squarified
from ultrametric import ultrametric

# estimated population of the states in 2020, in thousands (IBGE)
POP = {"Center-West": {"DF": 3055, "GO": 7114, "MS": 2809, "MT": 3526},
       "Southeast": {"ES": 4064, "MG": 21293, "RJ": 17366, "SP": 46289},
       "North": {"AC": 894, "AM": 4208, "AP": 862, "PA": 8691, "RO": 1796, "RR": 631, "TO": 1590},
       "Northeast": {"AL": 3352, "BA": 14931, "CE": 9187, "MA": 7115, "PB": 4039, "PE": 9617, "PI": 3281, "RN": 3534, "SE": 2319},
       "South": {"PR": 11517, "RS": 11423, "SC": 7253}}


def equal_leaves(children, v=0):
    """Naive drawing: leaves at equal intervals and parents midway between their children."""
    P, x = {}, [0.]
    def visit(v, y):
        if children[v]:
            for f in children[v]: visit(f, y + 1)
            P[v] = (P[children[v][0]][0] + P[children[v][-1]][0]) / 2, y
        else: P[v] = x[0], y; x[0] += 1
    visit(v, 0); return P


def random_tree(n, seed):
    g = np.random.default_rng(seed); F = [[] for _ in range(n)]; level = [0] * n
    for i in range(1, n):
        q = [j for j in range(i) if level[j] < 6 and len(F[j]) < 3]; j = q[int(len(q) * g.random()**.8)]; F[j].append(i); level[i] = level[j] + 1
    return F


def fig_layers():
    F = random_tree(60, 11); fig = plt.figure(figsize=(WIDTH, 3.3)); L = {}
    for r, P, t in (([0, .53, .6, .4], equal_leaves(F), "leaves at equal intervals"), ([0, .0, .6, .4], layered_tree(F), "Reingold and Tilford"), ([.6, .12, .4, .75], None, "radial form")):
        a = fig.add_axes(r)
        if P is None:
            Q = equal_leaves(F); m = sum(not f for f in F); P = {v: (y * np.cos(2 * np.pi * x / m), y * np.sin(2 * np.pi * x / m)) for v, (x, y) in Q.items()}; a.set_aspect("equal")
            for y in range(1, 1 + max(y for _, y in Q.values())): a.add_patch(plt.Circle((0, 0), y, fc="none", ec=".85", lw=.6))
        else: X = np.array(list(P.values())); L[t] = np.ptp(X[:, 0]); a.invert_yaxis(); a.set_xlim(-.5 + X[:, 0].min(), X[:, 0].min() + 29.5)
        for v, f in enumerate(F):
            for u in f: a.plot(*zip(P[v], P[u]), color=".5", lw=.7)
        a.plot(*np.array(list(P.values())).T, "o", ms=3, color=colors[0]); bare(a, t)
    print("nodes", len(F), "leaves", sum(not f for f in F), "widths", L, "largest level", np.bincount([int(y) for _, y in layered_tree(F).values()]).max()); save(fig, "tree_layers")


def treemap(method, w, h):
    R = sorted(POP.items(), key=lambda r: -sum(r[1].values())); S = []
    for (region, e), r in zip(R, method([sum(e.values()) for _, e in R], 0, 0, w, h)): e = sorted(e.items(), key=lambda q: -q[1]); S += [(region, uf, v, q) for (uf, v), q in zip(e, method([v for _, v in e], *r))]
    return S


def fig_treemap():
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.95), layout="constrained"); color = dict(zip(POP, ("#7FB3D5", "#E8B27A", "#8CC7B0", "#C9A6CF", "#D9D38C")))
    for a, (t, m) in zip(ax, (("slices", slices), ("squarified", squarified), ("bisection", bisection))):
        S = treemap(m, 1., 1.); q = np.array([max(w / h, h / w) for *_, (x, y, w, h) in S]); p = np.array([s[2] for s in S]); print(t, "ratio: median", np.median(q).round(2), "mean weighted by area", (q @ p / p.sum()).round(2), "maximum", q.max().round(1), S[q.argmax()][1])
        for r, uf, v, (x, y, w, h) in S:
            a.add_patch(plt.Rectangle((x, y), w, h, fc=color[r], ec="w", lw=.7))
            if min(w, h) > .075: a.text(x + w / 2, y + h / 2, uf, ha="center", va="center", fontsize=6)
        a.set(xlim=(0, 1), ylim=(1, 0), aspect="equal"); bare(a, t)
    for r, e in POP.items(): v = np.array(list(e.values())); print(r, sum(v), "rho", (v.max() / v.min()).round(1), "bound", round(max(3, 1 + v.max() / v.min()), 1))
    v = np.array([sum(e.values()) for e in POP.values()]); print("regions rho", (v.max() / v.min()).round(2)); save(fig, "tree_treemap")


def fig_decision():
    X, r, n = read("wines"); c = [n.index("flavanoids"), n.index("proline")]; D = X[:, c] / [1, 100]; y = np.array([int(k[1]) - 1 for k in r]); lim = np.array([[0, 5.4], [2.4, 17.2]])
    gini = lambda y: 1 - ((np.bincount(y, minlength=3) / len(y))**2).sum() if len(y) else 0
    def split(i, R, depth):
        if depth == 0 or gini(y[i]) == 0: return [(R, np.bincount(y[i], minlength=3).argmax(), i)], []
        M = []
        for j in (0, 1):
            v = np.unique(D[i, j])
            for t in (v[1:] + v[:-1]) / 2: e = D[i, j] < t; M.append((e.sum() * gini(y[i[e]]) + (~e).sum() * gini(y[i[~e]]), j, t))
        _, j, t = min(M); e = D[i, j] < t; A, B = R.copy(), R.copy(); A[j, 1] = B[j, 0] = t; print("split", ["flavanoids", "proline/100"][j], round(t, 2), "items", len(i)); a, b = split(i[e], A, depth - 1), split(i[~e], B, depth - 1); return a[0] + b[0], [(j, t, R)] + a[1] + b[1]
    F, C = split(np.arange(len(y)), lim, 2); print("accuracy", sum((y[i] == k).sum() for _, k, i in F), "of", len(y))
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.2), layout="constrained", width_ratios=(1.5, 1)); a = ax[0]
    for R, k, _ in F: a.add_patch(plt.Rectangle(R[:, 0], *(R[:, 1] - R[:, 0]), fc=colors[k], alpha=.18, lw=0))
    for j, t, R in C: a.plot(*(([t, t], R[1]) if j == 0 else (R[0], [t, t])), color="k", lw=.9)
    for k, m in enumerate("o^s"): a.plot(*D[y == k].T, m, ms=2.8, color=colors[k], mew=0, alpha=.8)
    a.set(xlim=lim[0], ylim=lim[1], xlabel="flavanoids", ylabel="proline / 100"); a = ax[1]
    for R in ((0, 0, 2, 1), (2, 0, 1, 2), (1, 2, 2, 1), (0, 1, 1, 2), (1, 1, 1, 1)): a.add_patch(plt.Rectangle(R[:2], *R[2:], fc=".93", ec="k", lw=.9))
    a.set(xlim=(-.05, 3.05), ylim=(-.05, 3.05), aspect="equal"); bare(a); save(fig, "tree_decision")


def agreement(a, b):
    """Largest fraction of items whose labels coincide, up to renaming the clusters."""
    from scipy.optimize import linear_sum_assignment
    T = np.array([[(a == i).sum() if j is None else ((a == i) & (b == j)).sum() for j in np.unique(b)] for i in np.unique(a)]); i, j = linear_sum_assignment(-T); return T[i, j].sum() / len(a)


def fig_dendrograms():
    X, r, _ = read("wines"); Z = (X - X.mean(0)) / X.std(0, ddof=1); d = pdist(Z); g = np.random.default_rng(0); fig, ax = plt.subplots(3, 1, figsize=(WIDTH, 3.9), layout="constrained"); E = pdist(Z + .1 * g.standard_normal(Z.shape)); print("largest change in the distances", abs(E - d).max().round(3)); k = 0
    for m, t in (("single", "single linkage"), ("average", "average linkage"), ("complete", "complete linkage"), ("ward", "Ward")):
        L = linkage(d, m); c = cophenet(L); q = fcluster(L, 3, "maxclust"); print(t, "cophenetic correlation", np.corrcoef(c, d)[0, 1].round(3), "agreement", round(agreement(q, r), 3), "sizes", np.bincount(q)[1:], "largest change with noise", abs(cophenet(linkage(E, m)) - c).max().round(3), "max height", c.max().round(2))
        if m == "single": assert np.allclose(squareform(c), ultrametric(squareform(d)))
        if m in ("single", "complete", "average"):
            a = ax[k]; k += 1; R = dendrogram(L, ax=a, no_labels=True, color_threshold=0, above_threshold_color=".35"); [l.set_linewidth(.6) for l in a.collections]
            for i, v in enumerate(R["leaves"]): a.plot(5 + 10 * i, -.035 * c.max(), "s", ms=1.9, color=colors[int(r[v][1]) - 1], mew=0, clip_on=False)
            a.set_ylim(-.07 * c.max(), None); a.set_title(t); a.spines["bottom"].set_visible(False); a.set_ylabel("height")
    save(fig, "tree_dendrograms")


if __name__ == "__main__":
    F = [fig_layers, fig_treemap, fig_decision, fig_dendrograms]
    main({f.__name__: f for f in F}, F)
