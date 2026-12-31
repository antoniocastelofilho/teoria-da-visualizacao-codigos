"""Generates the figures and the numbers in the tables of Chapter 11."""
from figures_base import *
from math import erf
import zlib
from compress import compress, decompress
from figures_ch7 import catarina
from marching_cubes import marching_cubes
from mesh_measures import mesh_measures
from levels import levels, coarsen
from order import observed_order

Phi = np.vectorize(lambda x: .5 * (1 + erf(x / 2**.5)))


def knee():
    d = load("knee"); return d["f"].astype(float), d["h"]


def fig_levels():
    """A slice of the knee reduced before and after the transfer function."""
    f, _ = knee(); g = f[:, 82, :][:152, :176]; T = lambda x: np.exp(-((x - 250) / 60)**2); N = levels(g); M = levels(T(g)); k = 3
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.5), layout="constrained")
    for a, I, t, v in zip(ax, (g, T(g), T(N[k]), M[k]), ("data", "$T(f)$", "$T$ of the mean", "mean of $T$"), ((-300, 900), (0, 1), (0, .5), (0, .5))): a.imshow(I[:, ::-1].T, cmap="gray", vmin=v[0], vmax=v[1]); bare(a, t)
    s = [coarsen(q) for q in N[:-1]]; print("mean of T per level (T of the mean, mean of T):", [(T(a).mean().round(4), b.mean().round(4)) for a, b in zip(N[:5], M[:5])]); print("range per level", [(q.min().round(), q.max().round()) for q in N[:5]]); print("fraction above 300", [(q > 300).mean().round(4) for q in N[:5]])
    save(fig, "trust_levels")


def tab_compress():
    f, h = knee(); raw = f.astype("<i2").tobytes(); print("raw", len(raw), "zlib", len(zlib.compress(raw)), "ratio", len(raw) / len(zlib.compress(raw)))
    for e in (.5, 5, 20, 50, 100):
        b = compress(f, e); g = decompress(b, f.shape, e); d = abs(g - f).max(); gr = max(abs(np.gradient(g - f, axis=k)).max() for k in range(3)); I = (f > 300) != (g > 300); print(e, "error", d, "bits/value", round(8 * len(b) / f.size, 2), "ratio", round(len(raw) / len(b), 1), "largest gradient error (per cell)", gr, "side changes at 300: %.3f%%" % (100 * I.mean()))


def fig_compress():
    """Shading of a smooth field before and after compression."""
    n = 240; e = np.linspace(-1, 1, n); x, y = np.meshgrid(e, e, indexing="ij"); f = np.exp(-(x**2 + 2 * y**2)) + .3 * np.sin(4 * x + 2 * y); r = .01 * np.ptp(f); g = decompress(compress(f, r), f.shape, r)
    def light(f): a, b = np.gradient(f, e, e); N = np.stack([-a, -b, np.ones_like(a)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); return np.clip(N @ np.array([-.5, .5, .7]), 0, 1)
    print("eps", r, "error", abs(f - g).max(), "bits", 8 * len(compress(f, r)) / f.size); fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.45), layout="constrained")
    for a, I, t in zip(ax, (f, g, light(f), light(g)), ("$f$", "$\\tilde f$", "light on $f$", "light on $\\tilde f$")): a.imshow(I.T, cmap="gray", origin="lower"); bare(a, t)
    save(fig, "trust_compress")


def sphere(n, midpoint=False):
    e = np.linspace(-1, 1, n + 1); X = np.stack(np.meshgrid(e, e, e, indexing="ij"), -1); c = np.array([.013, .021, -.017]); f = .7 - np.linalg.norm(X - c, axis=-1)
    P, T = marching_cubes(np.where(f > 0, 1., -1.) if midpoint else f, 0.); P = P * 2 / n; return mesh_measures(P, T)


def fig_order():
    N = np.array([10, 20, 40, 80]); A0, V0 = 4 * np.pi * .7**2, 4 / 3 * np.pi * .7**3; fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 1.9), layout="constrained")
    for m, name, c in ((False, "linear interpolation", colors[0]), (True, "midpoint", colors[1])):
        M = [sphere(n, m) for n in N]; A = np.array([q[2] for q in M]); V = np.array([abs(q[3]) for q in M]); print(name, "areas", A.round(5), "volumes", V.round(5)); p, x, e = observed_order(A); print("  area: order", p.round(2), "extrapolated", x.round(5), "est. error", e, "exact", A0, "errors", abs(A - A0)); p, x, e = observed_order(V); print("  volume: order", p.round(2), "extrapolated", x.round(5), "exact", V0, "errors", abs(V - V0))
        for a, q, z in zip(ax, (A, V), (A0, V0)): a.loglog(N, abs(q - z) / z, "o-", ms=3, lw=1, color=c, label=name)
    for a, t in zip(ax, ("area", "volume")): a.set_title(t); a.set_xlabel("cells per side"); a.loglog(N, .6 / N**2, ":", color="0.5", lw=.9); a.minorticks_off(); a.set_xticks(N, N)
    ax[0].set_ylabel("relative error"); ax[0].legend(fontsize=7, loc="lower left"); save(fig, "trust_order")


def ensemble(m=40, n=70, s=.12, seed=1):
    from scipy.ndimage import gaussian_filter
    e = np.linspace(-1, 1, n); x, y = np.meshgrid(e, e, indexing="ij"); f = 1.1 * np.exp(-((x + .35)**2 + (y + .1)**2) / .12) + .75 * np.exp(-((x - .4)**2 + (y - .15)**2) / .2); g = np.random.default_rng(seed); R = np.stack([gaussian_filter(g.standard_normal((n, n)), 8, mode="wrap") for _ in range(m)]); return e, f, f + s * R / R.std()


def fig_uncertainty():
    e, f, F = ensemble(); c = .5; fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained")
    for g in F[:20]: ax[0].contour(e, e, g.T, [c], colors=[colors[0]], linewidths=.4)
    p = (F >= c).mean(0); ax[1].contourf(e, e, p.T, [.025, .25, .5, .75, .975, 1.01], cmap="Blues", vmin=-.1, vmax=1.1); ax[1].contour(e, e, p.T, [.5], colors="k", linewidths=.8); ax[2].contour(e, e, F.mean(0).T, [c], colors="k", linewidths=1); s = F.std(0, ddof=1); gx, gy = np.gradient(F.mean(0), e, e); ax[2].contourf(e, e, (abs(F.mean(0) - c) / s).T, [0, 1.96], colors=[colors[1]], alpha=.45)
    for a, t in zip(ax, ("twenty isolines", "probability of $f\\geq c$", "isoline of the mean")): a.set_aspect("equal"); bare(a, t)
    save(fig, "trust_uncertainty")
    # coverage: does the pointwise 95% band contain the whole isoline?
    e, f, F = ensemble(2000, 70, .12, 5); Z = abs(F - f) / .12; band = lambda k: np.mean([(abs(f - c)[(np.diff(np.sign(np.pad(g, ((0, 1), (0, 0)), mode="edge") - c), axis=0) != 0)] <= k * .12).all() for g in F]); print("whole isoline in the pointwise band", band(1.96), "pointwise", (Z <= 1.96).mean()); q = np.quantile(Z.max((1, 2)), .95); print("quantile of the maximum", q, "covers", band(q))


def tab_sample():
    g = np.random.default_rng(0)
    for eps in (.05, .02, .01, .005): n = np.log(2 * 2500 / .05) / 2 / eps**2; print(eps, "one pixel", np.ceil(np.log(2 / .05) / 2 / eps**2), "2500 cells", np.ceil(n))
    N = 2_000_000; X = np.clip(.5 + .15 * g.standard_normal((N, 2)), 0, .9999); i = lambda X: np.bincount((X * 50).astype(int) @ [50, 1], minlength=2500) / len(X); H = i(X)
    for n in (1000, 10000, 57565): print(n, "largest error of a cell", abs(i(X[g.choice(N, n, replace=False)]) - H).max())


if __name__ == "__main__":
    main(globals(), [fig_levels, tab_compress, fig_compress, fig_order, fig_uncertainty, tab_sample])
