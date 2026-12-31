"""Generates the figures and the numbers in the tables of Chapter 10."""
from figures_base import *
from scipy.ndimage import label
from tree import contour_tree
from clusters import clusters
from mesh import vertex_type, neighbors
from persistence import persistence


def hill(n=81):
    """Sum of Gaussians with three maxima and one depression."""
    e = np.linspace(-1, 1, n); x, y = np.meshgrid(e, e, indexing="ij"); f = np.zeros((n, n))
    for a, u, v, s in ((1., -.45, -.35, .3), (.8, .5, -.3, .27), (.9, .05, .5, .28), (-.3, .1, -.02, .2)): f += a * np.exp(-((x - u)**2 + (y - v)**2) / 2 / s**2)
    f[[0, -1]] = f[:, [0, -1]] = -.02; return e, f


def diagram(ax, f, P, tau=None, **k):
    f = np.asarray(f); a, b = f.min(), f.max(); ax.plot([a, b], [a, b], color="0.6", lw=.7); q = np.array([(f[s], f[m]) for m, s in P] + [(a, b)]); ax.plot(*q.T, "o", ms=2.8, mec="none", **k)
    if tau: ax.plot([a, b - tau], [a + tau, b], color="0.3", lw=.7, ls="--")
    ax.set_xlabel("death", labelpad=1); ax.set_ylabel("birth", labelpad=1); ax.set_aspect("equal"); ax.spines[["top", "right"]].set_visible(False)


LEVELS = (.95, .6, .385, .3, .05)


def fig_sweep():
    e, f = hill(); n = len(e); P = persistence(f.ravel(), neighbors(n, n)); g = f.ravel(); print("pairs", sorted([(round(g[m], 3), round(g[s], 3)) for m, s in P], reverse=True)[:6]); t = vertex_type(f, n, n); print("types", {k: int((t == k).sum()) for k in np.unique(t)})
    fig, ax = plt.subplots(1, 5, figsize=(WIDTH, 1.25), layout="constrained")
    for a, c in zip(ax, LEVELS):
        A = f >= c; r = label(A)[1]; b = label(np.pad(~A, 1, constant_values=True), np.ones((3, 3)))[1] - 1; a.contour(e, e, f.T, 12, colors="0.75", linewidths=.4); a.contourf(e, e, f.T, [c, 9], colors=[colors[0]], alpha=.6); bare(a, f"$c={str(c)}$"); a.set_aspect("equal"); a.set_xlabel(f"$\\chi={r}-{b}={r - b}$", fontsize=8, labelpad=2); print(c, r, b)
    save(fig, "top_sweep")


def signal(n=400):
    x = np.linspace(0, 1, n); return x, .55 * np.exp(-((x - .2) / .07)**2) + 1. * np.exp(-((x - .5) / .1)**2) + .75 * np.exp(-((x - .8) / .06)**2) + .25 * np.exp(-((x - .67) / .05)**2) + .1 * x


def fig_bars():
    x, f = signal(); n = len(x); V = [[j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]; g = f + np.random.default_rng(2).uniform(-.06, .06, n)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained", width_ratios=(1.35, 1.35, 1))
    for a, h, t in zip(ax, (f, g), ("$f$", "$g$, with $|f-g|\\leq0.06$")):
        P = persistence(h, V); a.plot(x, h, color="0.3", lw=.7); a.spines[["top", "right"]].set_visible(False); a.set_title(t, fontsize=8, pad=2); a.set_xticks([]); a.set_ylim(-.08, 1.2)
        for m, s in P + [(int(h.argmax()), int(h.argmin()))]:
            if h[m] - h[s] > .12: a.plot([x[m]] * 2, [h[s], h[m]], color=colors[1], lw=1.6)
        print(t, len(P) + 1, "maxima; persistences", np.sort([h[m] - h[s] for m, s in P])[::-1][:5].round(3))
    diagram(ax[2], g, persistence(g, V), color="0.55"); q = persistence(f, V); ax[2].plot([f[s] for _, s in q] + [f.min()], [f[m] for m, _ in q] + [f.max()], "o", ms=4.5, mfc="none", mec=colors[1]); save(fig, "top_bars")


def fig_contour():
    e, f = hill(41); n = len(e); g = f.ravel(); A = np.array([v for v in np.ndindex(n, n)]); V = neighbors(n, n); ar = np.array([(i, j) for i in range(n * n) for j in V[i] if i < j]); T = contour_tree(g, ar)
    # the border creates short arcs: discards leaves with height below 0.02
    while True:
        gr = {}
        for a, b in T: gr[a] = gr.get(a, 0) + 1; gr[b] = gr.get(b, 0) + 1
        c = [(g[a] - g[b], a, b) for a, b in T if (gr[a] == 1 or gr[b] == 1) and g[a] - g[b] < .02]
        if not c: break
        _, a, b = min(c); T.remove((a, b)); s = b if gr[a] == 1 else a; above = [q for q in T if q[1] == s]; below = [q for q in T if q[0] == s]
        if len(above) == 1 and len(below) == 1: T.remove(above[0]); T.remove(below[0]); T.append((above[0][0], below[0][1]))
    print("arcs", [(A[a].tolist(), A[b].tolist(), round(g[a], 3), round(g[b], 3)) for a, b in T]); fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.), layout="constrained"); ax[0].contour(e, e, f.T, 22, colors="0.6", linewidths=.5)
    N = sorted({v for q in T for v in q}); 
    for a, b in T:
        for u, z in ((ax[0], None), (ax[1], g)):
            p = e[A[[a, b]]]; u.plot(p[:, 0], p[:, 1] if z is None else z[[a, b]], color=colors[0], lw=1.2)
    for v in N:
        k = "o" if sum(v in q for q in T) == 1 else "s"; ax[0].plot(*e[A[v]], k, ms=4, color=colors[1] if k == "o" else "w", mec="k", mew=.7); ax[1].plot(e[A[v][0]], g[v], k, ms=4, color=colors[1] if k == "o" else "w", mec="k", mew=.7)
    ax[0].set_aspect("equal"); bare(ax[0], "isolines"); ax[1].set_xticks([]); ax[1].set_ylabel("value of $f$", labelpad=1); ax[1].set_title("contour tree", fontsize=8, pad=2); ax[1].spines[["top", "right", "bottom"]].set_visible(False); save(fig, "top_contour")


def fig_clusters():
    from figures_ch8 import C, S, W
    g = np.random.default_rng(3); X = np.concatenate([c + S * .85 * g.standard_normal((int(130 * w), 2)) for w, c in zip(W, C)]); n = 90; e = np.linspace(-2.8, 2.8, n); G = np.stack(np.meshgrid(e, e, indexing="ij"), -1); V = neighbors(n, n); fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.8), layout="constrained")
    for h in (.12, .18, .25, .35, .5):
        f = np.exp(-((G[:, :, None] - X)**2).sum(-1) / 2 / h**2).mean(-1).ravel(); f /= f.max(); P = persistence(f, V); p = np.sort([f[m] - f[s] for m, s in P] + [1. - f.min()])[::-1]; print("h", h, "maxima", len(p), "persistences", p[:6].round(3))
        if h == .18:
            tau = (p[2] + p[3]) / 2; I = np.array(clusters(f, V, tau)); print("threshold", tau, "clusters", len(set(I))); m = [a for a, _ in P] + [int(f.argmax())]; q = G.reshape(-1, 2); j = np.rint((X + 2.8) / 5.6 * (n - 1)).astype(int); r = I[j[:, 0] * n + j[:, 1]]
            ax[0].contour(e, e, f.reshape(n, n).T, 10, colors="0.6", linewidths=.5); ax[0].plot(*q[m].T, ".", ms=3, color=colors[1]); diagram(ax[1], f, P, tau, color=colors[1])
            for k, u in enumerate(sorted(set(r), key=lambda u: -f[u])): ax[2].plot(*X[r == u].T, ".", ms=1.8, color=colors[k])
            d = np.concatenate([np.full(int(130 * w), k) for k, w in enumerate(W)]); print("agreement with the origin", sum(max((d[r == u] == k).sum() for k in range(3)) for u in set(r)) / len(X))
    for a, t in ((ax[0], "density, $h=0.18$"), (ax[2], "three clusters")): a.set(xlim=(-2.8, 2.8), ylim=(-2.8, 2.8), aspect="equal"); bare(a, t)
    save(fig, "top_clusters")


def tab_noise():
    """Maxima of the hill with uniform noise in [-a, a], before and after the threshold 2a."""
    e, f = hill(); n = len(e); V = neighbors(n, n)
    for a in (0, .01, .02, .05, .1, .2):
        r = []
        for k in range(10):
            g = (f + np.random.default_rng(k).uniform(-a, a, f.shape)).ravel(); p = np.array([g[m] - g[s] for m, s in persistence(g, V)] + [g.max() - g.min()]); r.append((len(p), (p > max(2 * a, 1e-9)).sum(), np.sort(p)[::-1][3]if len(p)>3 else 0.))
        print(a, np.mean(r, 0).round(3), "above 2a, min and max", min(q[1] for q in r), max(q[1] for q in r), "largest false one", round(max(q[2] for q in r), 3))


if __name__ == "__main__":
    main(globals(), [fig_sweep, fig_bars, fig_contour, fig_clusters, tab_noise])
