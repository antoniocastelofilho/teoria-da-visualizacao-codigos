"""Generates the figures and the numbers in the tables of Chapter 7."""
from figures_base import *
from velocity import velocity
from lic import lic
from multilinear import multilinear
from rk4 import rk4
from seed_streamlines import seed_streamlines
from transport import transport


def catarina(level=850):
    """Wind (m/s) of hurricane Catarina, on March 27, 2004, in km from the corner of the grid, and the coast."""
    d = load("catarina"); k = list(d["level"]).index(level)
    c = np.cos(np.radians(28)) * 111.2, 111.2; o = np.array([d["lon"][0], d["lat"][0]])
    return np.stack([d["u"][..., k], d["v"][..., k]], -1) / 100, .25 * np.array(c), (d["coast"] - o) * c


def arrow(a, p, q, color):
    a.annotate("", q, p, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1, shrinkA=0, shrinkB=0, mutation_scale=7))


def fig_three():
    t = 1.9 * np.pi; x = np.linspace(0, t, 300)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.35), layout="constrained", sharey=True)
    for y in np.arange(-6, 8, .8): ax[0].plot(x, y + np.cos(t) * x, color=colors[0], lw=.9)
    ax[1].plot(x, np.sin(x), color=colors[1]); ax[2].plot(x, np.sin(t) - np.sin(t - x), color=colors[2])
    for a, n in zip(ax, ("streamline, at one instant", "pathline", "streakline")): a.plot(0, 0, "o", color="0.2", ms=3); a.set(ylim=(-2.2, 2.2), xlim=(-.2, t)); bare(a, n)
    save(fig, "lin_three")


rotation = lambda x, t=0: np.stack([-x[..., 1], x[..., 0]], -1)


def step(method, v, x, h):
    if method == "euler": return x + h * v(x)
    if method == "rk2": return x + h * v(x + h / 2 * v(x))
    return rk4(lambda y, t: v(y), x, h, 1)[-1]


def fig_integrators():
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.65), layout="constrained")
    for a, m, t in zip(ax, ("euler", "rk2", "rk4"), ("Euler", "Runge-Kutta 2", "Runge-Kutta 4")):
        h = .5; X = [np.array([1., 0])]
        for _ in range(38): X.append(step(m, rotation, X[-1], h))
        X = np.array(X); u = np.linspace(0, 2 * np.pi, 200); a.plot(np.cos(u), np.sin(u), color="0.75", lw=2); a.plot(*X.T, color=colors[1], lw=.9, marker="o", ms=1.8)
        print(m, np.linalg.norm(X[-1])); a.set(aspect="equal", xlim=(-3, 3), ylim=(-3, 3)); bare(a, t)
    save(fig, "lin_integrators")


def fig_catarina():
    f, h, coast = catarina(); n = np.array(f.shape[:2]) - 1; size = n * h
    v = lambda x: np.stack([multilinear(f[..., k], np.clip(x / h, 0, n)) for k in (0, 1)], -1)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained")
    g = np.stack(np.meshgrid(*[np.linspace(.03, .97, 16) * c for c in size], indexing="ij"), -1).reshape(-1, 2); w = v(g)
    ax[0].quiver(*g.T, *w.T, color=colors[0], scale=230, width=.007)
    for L in seed_streamlines(v, (0, 0), size, 75):
        ax[1].plot(*L.T, color=colors[0], lw=.7); k = len(L) // 2; arrow(ax[1], L[k - 1], L[k + 1], colors[0]) if len(L) > 12 else None
    m = np.array([420, int(420 * size[1] / size[0])]); x = (np.stack(np.indices(m), -1) + .5) / m * size
    V = v(x.reshape(-1, 2)).reshape(*m, 2); I = lic(V, np.random.default_rng(0).random(m), 24); s = np.linalg.norm(V, axis=-1)
    I = np.clip(.5 + (I - I.mean()) / (4 * I.std()), 0, 1); print("largest wind speed", s.max())
    c = plt.get_cmap("viridis")(s / s.max())[..., :3]; ax[2].imshow(np.swapaxes(c * (.45 + .8 * I[..., None]), 0, 1).clip(0, 1), origin="lower", extent=(0, size[0], 0, size[1]))
    for a, t in zip(ax, ("arrows", "streamlines", "texture and speed")): a.plot(*coast.T, color="k" if a is not ax[2] else "w", lw=.8); a.set(xlim=(0, size[0]), ylim=(0, size[1]), aspect="equal"); bare(a, t)
    save(fig, "lin_catarina")


def fig_lic():
    n = 220; x = (np.stack(np.indices((n, n)), -1) + .5) / n * np.pi * 1.5 - .4
    V = np.stack([-np.sin(x[..., 0]) * np.cos(x[..., 1]), np.cos(x[..., 0]) * np.sin(x[..., 1])], -1); r = np.random.default_rng(1).random((n, n))
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.4), layout="constrained")
    for a, m, t in zip(ax, (0, 10, 60, 60), ("noise", "$m=10$", "$m=60$", "$m=60$, with contrast")):
        I = lic(V, r, m); print(m, "relative std", I.std() / r.std(), "predicted", 1 / np.sqrt(m + 1))
        if a is ax[3]: I = np.clip(.5 + (I - I.mean()) / (4 * I.std()), 0, 1)
        a.imshow(I.T, origin="lower", cmap="gray", vmin=0, vmax=1); bare(a, t)
    save(fig, "lin_lic")


def fig_flow():
    g = np.random.default_rng(0); x = g.standard_normal((6000, 2)) * .8; lp = -(x**2).sum(1) / 2 / .64 - np.log(2 * np.pi * .64)
    v = lambda z, t: np.stack([2 * z[:, 0] - 2 * z[:, 0]**3, -.6 * z[:, 1]], 1); div = lambda z, t: 2 - 6 * z[:, 0]**2 - .6
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.5), layout="constrained")
    for a, T in zip(ax, (0, .4, .8)):
        y, l = (x, lp) if T == 0 else transport(v, div, x, lp, T, 200); o = l.argsort()
        a.scatter(*y[o].T, c=l[o], s=1.2, cmap="viridis", vmin=-6, vmax=1.5, lw=0, rasterized=True); a.set(xlim=(-2, 2), ylim=(-2, 2), aspect="equal"); bare(a, f"$t={T}$")
        c = abs(y[:, 0]) < .1; print(T, "density at x~0", np.exp(l[c & (abs(y[:, 1]) < .1)]).mean(), "max", np.exp(l.max()))
    save(fig, "lin_flow")


psi = lambda x: np.sin(x[..., 0]) * np.sin(x[..., 1]) + .3 * np.sin(2 * x[..., 0] + x[..., 1])
def vpsi(x):
    a, b = x[..., 0], x[..., 1]; q = .3 * np.cos(2 * a + b)
    return np.stack([np.sin(a) * np.cos(b) + q, -np.cos(a) * np.sin(b) - 2 * q], -1)


def interpolated(hg):
    n = int(np.ceil(4 / hg)) + 1; G = vpsi(np.stack(np.indices((n, n)), -1) * hg); return lambda x: np.stack([multilinear(G[..., k], np.atleast_2d(x) / hg) for k in (0, 1)], -1).reshape(np.shape(x))


def tab_order():
    x0 = np.array([1.1, .9]); T = 6.
    ref = lambda v, N: np.array(rk4(lambda y, t: v(y), x0, T / N, N)[-1])
    exact = ref(vpsi, 20000); vi = interpolated(.2); ei = ref(vi, 40000); print("distance between the exact ones", np.linalg.norm(exact - ei))
    for N in (30, 60, 120, 240, 480):
        r = []
        for v, e in ((vpsi, exact), (vi, ei)):
            for m in ("euler", "rk2", "rk4"):
                x = x0
                for _ in range(N): x = step(m, v, x, T / N)
                r.append(np.linalg.norm(x - e))
        print(T / N, " ".join(f"{q:.1e}" for q in r))


def tab_spiral():
    x0 = np.array([1.1, .9])
    for hg in (.4, .2, .1, .05):
        v = interpolated(hg); X = rk4(lambda y, t: v(y), x0, .02, 5000); p = psi(X)
        g = np.random.default_rng(0).random((4000, 2)) * 3 + .3; e = 1e-5
        dv = (v(g + [e, 0]) - v(g - [e, 0]))[:, 0] / 2 / e + (v(g + [0, e]) - v(g - [0, e]))[:, 1] / 2 / e
        ang = np.unwrap(np.arctan2(*(X - X.mean(0)).T[::-1])); print(hg, "max div", abs(dv).max(), "psi", p[0], "->", p[-1], "turns", abs(ang[-1] - ang[0]) / 2 / np.pi)


def fig_diffusion():
    g = np.random.default_rng(1); d = np.array([[-1.6], [-1.2], [1.0], [1.4], [1.7]]); n = 40; z = np.sort(g.normal(size=n)); k = g.integers(5, size=n); fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained", width_ratios=[1, 1, 1.05]); a = ax[0]; a.plot([0, 1], [z, d[k, 0]], color=colors[1], lw=.6); a.set_title("mixtures"); a.set_ylabel("$x$")
    t = 1 - np.geomspace(1, 1e-3, 400); x = np.linspace(-2.6, 2.6, 40)[:, None]; L = [x]
    for s, u in zip(t, t[1:]): h = u - s; q = velocity(x, s, d); x = x + h * velocity(x + h / 2 * q, s + h / 2, d); L.append(x)
    L = np.array(L)[..., 0]; print("order kept", (np.diff(L, axis=1) > 0).all(), "final distance to the nearest data point", abs(L[-1][:, None] - d.T).min(1).max()); a = ax[1]; a.plot(t, L, color=colors[0], lw=.6); a.set_title("lines of the field")
    for a in ax[:2]: a.set_ylim(-2.7, 2.7); a.set_xlabel("$t$"); a.set_xticks([0, 1])
    u = np.linspace(-2.7, 2.7, 1500); a = ax[2]
    for s, c in ((.5, ".7"), (.8, colors[1]), (.95, colors[0])): p = np.exp(-(u[:, None] - s * d.T)**2 / (2 * (1 - s)**2)).mean(1) / ((1 - s) * np.sqrt(2 * np.pi)); a.semilogy(u, p, color=c, lw=1, label=f"$t={str(s)}$"); print(s, "smallest density between the groups", p[abs(u) < .9].min())
    a.set_ylim(1e-10, 1e10); a.set_xlabel("$x$"); a.legend(fontsize=7, loc="upper center", borderaxespad=0.1); a.set_title("density"); save(fig, "lin_diffusion")


if __name__ == "__main__":
    main(globals(), [fig_three, fig_integrators, fig_catarina, fig_lic, fig_flow, tab_order, tab_spiral, fig_diffusion])
