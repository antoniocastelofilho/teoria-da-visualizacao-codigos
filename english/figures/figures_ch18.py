"""Generates the figures and the numbers in the tables of Chapter 18."""
from figures_base import *
from scipy.spatial.distance import pdist, squareform
from components import components
from figures_ch17 import read
from geodesics import geodesics
from guttman import stress, guttman
from positions import positions
from procrustes import procrustes
from quality import quality
from tsne import tsne
from umap import umap

dist = lambda X: squareform(pdist(X))


def digits(n=900):
    X, r, _ = read("digits"); return X[:n], r[:n]


def smacof(D, Y, steps=300, tol=1e-6):
    h = [stress(D, Y)]
    for _ in range(steps):
        Y = guttman(D, Y); h.append(stress(D, Y))
        if h[-2] - h[-1] < tol * h[-2]: break
    return Y, np.array(h)


def swiss_roll(n=800, seed=0, noise=0.):
    """Points on a flat strip rolled up in R^3; also returns the coordinates on the strip."""
    g = np.random.default_rng(seed); t = np.sqrt(g.uniform((1.5 * np.pi)**2, (4.5 * np.pi)**2, n)); h = g.uniform(0, 21, n)
    s = .5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t)); return np.c_[t * np.cos(t), h, t * np.sin(t)] + noise * g.standard_normal((n, 3)), np.c_[s, h]


def fig_swiss_roll():
    X, S = swiss_roll(); D, F = dist(X), dist(S); fig = plt.figure(figsize=(WIDTH, 2.75)); a = fig.add_axes([0, .42, .34, .58], projection="3d"); c = S[:, 0]
    a.scatter(X[:, 0], X[:, 1], X[:, 2], c=c, s=2, cmap="viridis", lw=0); a.view_init(12, -75); a.axis("off"); a.set_title("the data in $\\mathbb{R}^3$", y=.93)
    G = geodesics(D, 7); i = np.triu_indices(len(D), 1); q = G[i] / F[i]; print("graph/true ratio: 5%, 50%, 95%, max", np.quantile(q, [.05, .5, .95, 1]).round(3))
    P = components(X, 2)[0]; Y, l = positions(G, 2); print("eigenvalues", (l[:4] / l[0]).round(4), (l[-1] / l[0]).round(4)); Z = procrustes(Y, S); print("median position error", np.median(np.linalg.norm(Z - S, axis=1)).round(2), "length", np.ptp(S, 0).round(1))
    for k in (5, 7, 10, 14, 20): G2 = geodesics(D, k); print("k", k, "max of d_M/d_G", (F[i] / G2[i]).max().round(1), "connected", np.isfinite(G2).all())
    G2 = geodesics(D, 20); Y2 = positions(G2, 2)[0]
    for r, Y, t in (([.36, .5, .3, .4], P, "principal components"), ([.69, .5, .29, .4], Y2, "Isomap, 20 neighbors"), ([.02, .02, .96, .33], Z, "Isomap, 7 neighbors")): a = fig.add_axes(r); a.scatter(*Y.T, c=c, s=2.5, cmap="viridis", lw=0); a.set_aspect("equal"); bare(a, t)
    save(fig, "nbr_swiss_roll")


def maps(D, X, seed=0):
    Y0 = components(X, 2)[0]; return {"principal components": Y0, "stress": smacof(D, Y0)[0], "Isomap": positions(geodesics(D, 8), 2)[0], "t-SNE": tsne(D, 30, Y0)[0], "UMAP": umap(D, 15, Y0)}


def fig_maps():
    X, r = digits(); D = dist(X); M = maps(D, X); fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 4.7), layout="constrained"); i = np.triu_indices(len(D), 1)
    for t, Y in M.items():
        E = dist(Y); b = (D[i] @ E[i]) / (E[i] @ E[i]); s = np.sqrt(((D[i] - b * E[i])**2).sum() / (D[i]**2).sum()); print(t, "stress", s.round(3), "neighbors, trustworthiness, continuity", *[q.mean().round(3) for q in quality(D, E)], "pearson", np.corrcoef(D[i], E[i])[0, 1].round(3))
    for a, t in zip(ax.flat, ("stress", "Isomap", "t-SNE", "UMAP")):
        Y = M[t]
        for k in range(10): c = plt.cm.tab10(k); a.plot(*Y[r == str(k)].T, "o", ms=2, color=c, alpha=.5, mew=0); a.text(*np.median(Y[r == str(k)], 0), str(k), color=np.array(c[:3]) * .55, fontsize=12, ha="center", va="center", weight="bold")
        bare(a, t); a.set_aspect("equal", "datalim")
    save(fig, "nbr_maps")
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained", sharex=True)
    for a, t in zip(ax, ("principal components", "stress", "t-SNE")):
        E = dist(M[t])[i]; E = E if t != "t-SNE" else E * (D[i] @ E) / (E @ E); a.hexbin(D[i], E, gridsize=45, cmap="Blues", bins="log", mincnt=1, linewidths=0, rasterized=True); m = D.max(); a.plot([0, m], [0, m], color=colors[1], lw=.8); a.set_title(t, fontsize=8); a.set(xlabel="in the data", xlim=(0, m), ylim=(0, None)); a.locator_params(nbins=4)
    ax[0].set_ylabel("in the figure"); save(fig, "nbr_shepard")


def fig_equidistant():
    X, r = digits(500); D = dist(X); c = 200 * np.max(D)**2; E = np.sqrt((D**2 + c * (1 - np.eye(len(D)))) / c); i = np.triu_indices(len(D), 1); print("distances", (D[i].min(), D[i].max()), (E[i].min(), E[i].max())); Y0 = components(X, 2)[0]
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.6), layout="constrained", width_ratios=(1, 1.5, 1, 1.5)); S = []
    for k, (A, t) in enumerate(((D, "digits"), (E, "almost equidistant"))):
        Y, f = tsne(A, 30, Y0); S.append(Y); v = components(X if k == 0 else np.c_[X, np.sqrt(c / 2) * np.eye(len(X))], 2)[2]; print(t, "KL", f, "fraction of the two components", v[:2].sum() / v.sum()); a = ax[2 * k]; a.hist(A[i] / A[i].mean(), np.linspace(0, 2, 81), color=".6"); a.set(yticks=[], xticks=[0, 1, 2]); a.spines["left"].set_visible(False); a.set_title("distances / mean", fontsize=7.5); a = ax[2 * k + 1]
        for q in range(10): a.plot(*Y[r == str(q)].T, "o", ms=1.8, color=plt.cm.tab10(q), mew=0)
        bare(a); a.set_title(t, fontsize=8); a.set_aspect("equal")
    print("difference between the maps / size", np.linalg.norm(S[0] - S[1]) / np.linalg.norm(S[0])); save(fig, "nbr_equidistant")


def fig_misleading():
    g = np.random.default_rng(2); fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.45), layout="constrained")
    X = np.r_[g.normal(0, 1, (150, 2)), g.normal(0, .1, (150, 2)) + [6, 0]]; D = dist(X); Y = tsne(D, 30, X)[0]; e = lambda Y: [np.sqrt(((Y[s] - Y[s].mean(0))**2).sum(1).mean()) for s in (slice(150), slice(150, 300))]; print("radii in the data", np.round(e(X), 2), "in the map", np.round(e(Y), 2))
    Z = g.standard_normal((400, 50)); E = dist(Z); Z0 = components(Z, 2)[0]; W = [tsne(E, p, Z0)[0] for p in (3, 40)]
    for a, U, t, k in zip(ax, (X, Y, *W), ("two clusters", "t-SNE of the two", "noise, perplex. 3", "noise, perplex. 40"), (150, 150, 400, 400)): a.plot(*U[:k].T, "o", ms=1.7, color=colors[0], mew=0); a.plot(*U[k:].T, "o", ms=1.7, color=colors[1], mew=0); bare(a); a.set_title(t, fontsize=8); a.set_aspect("equal", "datalim")
    save(fig, "nbr_misleading")


def tab_hubs():
    X, r = digits(1797); D = dist(X); np.fill_diagonal(D, np.inf); c = np.bincount(D.argmin(1), minlength=len(D)); print("digits: largest number of items with the same nearest neighbor", c.max(), "items that are nobody's nearest neighbor", (c == 0).mean().round(3)); g = np.random.default_rng(0)
    for p in (2, 5, 10, 50, 500): D = dist(g.standard_normal((1000, p))); np.fill_diagonal(D, np.inf); c = np.bincount(D.argmin(1), minlength=1000); print(p, "max", c.max(), "above 5:", np.maximum(c - 5, 0).sum())


def tab_minima():
    X, r = digits(200); D = dist(X); g = np.random.default_rng(0); h = [smacof(D, components(X, 2)[0], 1000, 1e-7)[1]]; print("from the components", h[0][[0, 1, 10, -1]].round(0), len(h[0])); f = [smacof(D, g.standard_normal((200, 2)) * 10, 1000, 1e-7)[1][-1] for _ in range(20)]; print("from 20 random starts: min, median, max", np.quantile(f, [0, .5, 1]).round(0), "distinct", len(set(np.round(f, -1))))


if __name__ == "__main__":
    F = [fig_swiss_roll, fig_maps, fig_equidistant, fig_misleading, tab_hubs, tab_minima]
    main({f.__name__: f for f in F}, F)
