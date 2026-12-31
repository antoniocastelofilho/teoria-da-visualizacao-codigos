"""Generates the figures and the numbers in the tables of Chapter 2."""
from figures_base import *
from cubic import cubic
from kriging import kriging
from multilinear import multilinear
from scipy.spatial import Delaunay


def fig_grids():
    g = np.random.default_rng(3)
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.35), layout="constrained")
    def lines(a, X, Y):
        a.plot(X, Y, color="0.45", lw=.7); a.plot(X.T, Y.T, color="0.45", lw=.7)
        a.plot(X, Y, "o", color=colors[0], ms=2)
    u = np.linspace(0, 1, 7)
    lines(ax[0], *np.meshgrid(u, u))
    lines(ax[1], *np.meshgrid(u, u**2))
    r, t = np.meshgrid(.35 + .65 * u, u * np.pi / 2); lines(ax[2], r * np.cos(t), r * np.sin(t))
    b = np.linspace(0, 1, 6)
    P = np.vstack([[(s, 0), (s, 1), (0, s), (1, s)] for s in b]); P = np.unique(P, axis=0)
    Q = np.array([p for p in np.stack(np.meshgrid(b[1:-1], b[1:-1]), -1).reshape(-1, 2)]) + g.uniform(-.06, .06, (16, 2))
    P = np.vstack([P, Q]); ax[3].triplot(*P.T, Delaunay(P).simplices, color="0.45", lw=.7); ax[3].plot(*P.T, "o", color=colors[0], ms=2)
    for a, t in zip(ax, ("uniform", "rectilinear", "curvilinear", "unstructured")):
        bare(a, t); a.set_aspect("equal")
    save(fig, "dat_grids")


def fig_alias():
    x = np.linspace(0, 1, 1000)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.4), layout="constrained", sharey=True)
    for a, n in zip(ax, (10, 24, 90)):
        s = np.arange(n + 1) / n
        a.plot(x, np.cos(18 * np.pi * x), color="0.7", lw=.9)
        a.plot(s, np.cos(18 * np.pi * s), "-o", color=colors[1], lw=1, ms=2 if n < 50 else 0)
        a.set_title(f"{n} intervals"); a.set_xticks([0, 1]); a.set_yticks([-1, 0, 1])
    save(fig, "dat_alias")


def ml(p, fm=6, al=.25):
    x, y, z = np.moveaxis(np.asarray(p), -1, 0)
    r = np.sqrt(x**2 + y**2)
    return (1 - np.sin(np.pi * z / 2) + al * (1 + np.cos(2 * np.pi * fm * np.cos(np.pi * r / 2)))) / (2 * (1 + al))


def reconstruct(F, n, side, q):
    """Nearest, linear and cubic at q, from n intervals per axis on [-side, side], with one extra layer."""
    h = 2 * side / n
    e = -side + h * np.arange(-1, n + 2)
    f = F(np.stack(np.meshgrid(e, e, e, indexing="ij"), -1))
    x = (q + side) / h + 1
    return f[tuple(np.rint(x).astype(int).T)], multilinear(f, x), cubic(f, x)


def smooth(p):
    x, y, z = np.moveaxis(np.asarray(p), -1, 0)
    return np.exp(-(x**2 + 2 * y**2 + z**2)) + .3 * np.sin(2 * x + y) * z


def tab_order():
    q = np.random.default_rng(0).uniform(-1, 1, (20000, 3))
    previous = None
    for n in (10, 20, 40, 80):
        e = np.array([abs(r - smooth(q)).max() for r in reconstruct(smooth, n, 1, q)])
        print(n, " ".join(f"{v:.2e}" for v in e), "" if previous is None else np.round(previous / e, 2)); previous = e
    e = [np.sqrt(((r - ml(q))**2).mean()) for r in reconstruct(ml, 39, 1, q)]
    print("Marschner-Lobb 40^3, rms", np.round(e, 4), "std of the signal", ml(q).std().round(3))


def fig_interp():
    s = np.linspace(-1, 1, 360)
    q = np.stack([*np.meshgrid(s, s, indexing="ij"), np.zeros((360, 360))], -1).reshape(-1, 3)
    imgs = [ml(q), *reconstruct(ml, 39, 1, q)]
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.45), layout="constrained")
    for a, im, t in zip(ax, imgs, ("exact", "nearest", "trilinear", "cubic")):
        a.imshow(im.reshape(360, 360).T, origin="lower", cmap="gray", vmin=imgs[0].min(), vmax=imgs[0].max()); bare(a, t)
        print(t, "rms in the slice", np.sqrt(((im - imgs[0])**2).mean()).round(4))
    save(fig, "dat_interp")


def fig_derivative():
    """Error of the centered difference of sin x with noise."""
    g = np.random.default_rng(0)
    h = np.geomspace(3e-3, 1, 30)
    x = g.uniform(0, 2 * np.pi, 20000)
    fig, a = plt.subplots(figsize=(3.1, 1.9), layout="constrained")
    for color, s in zip(colors, (1e-4, 1e-3, 1e-2)):
        e = [np.sqrt((((np.sin(x + d) - np.sin(x - d) + s * (g.normal(size=x.size) - g.normal(size=x.size))) / (2 * d) - np.cos(x))**2).mean()) for d in h]
        theory = np.sqrt((h**2 / 6)**2 / 2 + s**2 / (2 * h**2)); h_opt = (3 * s)**(1 / 3)
        a.loglog(h, theory, color=color, lw=1); a.loglog(h, e, "o", color=color, ms=2.5)
        k = int(np.argmin(e)); a.text(h[0] * 1.05, theory[0] * 1.25, f"$\\sigma=10^{{{int(np.log10(s))}}}$", color=color, fontsize=8)
        print(f"sigma {s:g}: optimal h from the bound {h_opt:.3f}, measured {h[k]:.3f}, smallest error {e[k]:.2e}, bound at the optimum {np.sqrt(3) * h_opt**2 / 6:.2e}")
    a.set(xlabel="$h$", ylabel="error of the derivative", ylim=(4e-4, 9))
    save(fig, "dat_derivative")


def moons(n, g):
    t = g.uniform(0, np.pi, n); y = g.integers(0, 2, n)
    X = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), .5 - np.sin(t)])
    return X + g.normal(0, .28, (n, 2)), y


def validation_loss(u, data):
    """Squared validation error of kernel regression. u = (log10 of the width, log10 of the regularization)."""
    X, y, V, w = data
    K = lambda a, b: np.exp(-((a[:, None] - b)**2).sum(-1) / (2 * 10**(2 * u[0])))
    c = np.linalg.solve(K(X, X) + 10**u[1] * np.eye(len(X)), y - .5)
    return ((K(V, X) @ c + .5 - w)**2).mean()


def fig_response():
    g = np.random.default_rng(1)
    data = (*moons(80, g), *moons(400, g))
    lo, hi = np.array([-1.2, -4]), np.array([1, 1])
    n = 45
    G = np.stack(np.meshgrid(*[np.linspace(a, b, n) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 2)
    F = np.log10([validation_loss(u, data) for u in G])
    # 24 points of a Kronecker lattice
    X = lo + (hi - lo) * ((.5 + np.arange(1, 25)[:, None] * np.array([.7548776662, .5698402910])) % 1)
    f = np.log10([validation_loss(u, data) for u in X])
    widths = np.array([.45, 1.2])
    P, S = kriging(X, f, G, widths)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained")
    ext = (lo[0], hi[0], lo[1], hi[1]); v = dict(vmin=F.min(), vmax=np.quantile(F, .97))
    for a, z, t, k in zip(ax, (F, P, S), ("2025 evaluations", "24 evaluations", "standard deviation"), (dict(cmap="viridis", **v), dict(cmap="viridis", **v), dict(cmap="Blues"))):
        a.imshow(z.reshape(n, n).T, origin="lower", extent=ext, aspect="auto", interpolation="bilinear", **k)
        a.set_title(t); a.set_xlabel("$\\log_{10}$ width"); a.set_xticks([-1, 0, 1])
        if a is not ax[0]:
            a.plot(*X.T, "o", ms=2.2, color="w" if a is ax[1] else colors[1]); a.set_yticks([])
    ax[0].set_ylabel("$\\log_{10}\\lambda$")
    i, j = F.argmin(), P.argmin()
    ax[0].plot(*G[i], "x", color="w"); ax[1].plot(*G[j], "x", color="w")
    save(fig, "dat_response")
    e = abs(P - F)
    print("true minimum", G[i], 10**F[i], "predicted at", G[j], "true loss there", 10**F[j], "best of the 24", 10**f.min())
    print("median/max error (log10)", np.median(e), e.max(), "predicted std median/max", np.median(S), S.max(),
          "rank correlation", np.corrcoef(e.argsort().argsort(), S.argsort().argsort())[0, 1].round(2), "amplitude", np.ptp(F))
    for a, b in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1)):
        m = (S >= np.quantile(S, a)) & (S <= np.quantile(S, b)); print(f"third {a:.2f}: mean std {S[m].mean():.3f}, rms error {np.sqrt((e[m]**2).mean()):.3f}")


if __name__ == "__main__":
    main(globals(), [fig_grids, fig_alias, tab_order, fig_interp, fig_derivative, fig_response])
