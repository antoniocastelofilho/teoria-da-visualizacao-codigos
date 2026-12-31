"""Generates the figures and the numbers in the tables of Chapter 17."""
from figures_base import *
from scipy.spatial.distance import pdist, squareform
from parallel_analysis import parallel_analysis
from components import components
from positions import positions
from procrustes import procrustes
from random_projection import random_projection
from shared_neighbors import shared_neighbors

# state capitals: latitude and longitude of the seat, in degrees (IBGE), rounded
CAPITALS = {"Porto Velho": (-8.76, -63.90), "Rio Branco": (-9.97, -67.82), "Manaus": (-3.12, -60.02), "Boa Vista": (2.82, -60.68), "Belém": (-1.46, -48.49), "Macapá": (0.03, -51.07), "Palmas": (-10.24, -48.36), "São Luís": (-2.54, -44.28), "Teresina": (-5.09, -42.80), "Fortaleza": (-3.72, -38.54), "Natal": (-5.79, -35.20), "João Pessoa": (-7.12, -34.86), "Recife": (-8.05, -34.88), "Maceió": (-9.67, -35.74), "Aracaju": (-10.91, -37.07), "Salvador": (-12.97, -38.50), "Belo Horizonte": (-19.92, -43.94), "Vitória": (-20.32, -40.34), "Rio de Janeiro": (-22.91, -43.20), "São Paulo": (-23.53, -46.64), "Curitiba": (-25.42, -49.26), "Florianópolis": (-27.59, -48.55), "Porto Alegre": (-30.03, -51.23), "Campo Grande": (-20.45, -54.63), "Cuiabá": (-15.60, -56.10), "Goiânia": (-16.69, -49.26), "Brasília": (-15.78, -47.93)}


def read(name):
    """Numbers, labels and column names of a .csv file with the label in the last column."""
    T = [l.split(",") for l in (data_dir / CSV[name]).read_text().split()]
    return np.array([l[:-1] for l in T[1:]], float), np.array([l[-1] for l in T[1:]]), [COLUMNS.get(c, c) for c in T[0][:-1]]


def fig_projection():
    g = np.random.default_rng(3); c = np.array([[3., 0, 0], [-3, 1.2, 0], [0, -1.2, 1.3]]); r = np.repeat([0, 1, 2], 60); X = c[r] + g.normal(0, .42, (180, 3)); X -= X.mean(0); _, V, l = components(X, 3); print("variances", l.round(2), (l / l.sum()).round(3))
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.65), layout="constrained")
    for a, (i, j) in zip(ax, [(0, 1), (0, 2), (1, 2)]):
        Y = X @ V[:, [i, j]]; f = (l[i] + l[j]) / l.sum(); e = pdist(Y) / pdist(X); print(i, j, "fraction", f.round(3), "ratio: minimum, median", e.min().round(4), np.median(e).round(3))
        for k in range(3): a.plot(*Y[r == k].T, "o^s"[k], ms=2.4, color=colors[k], alpha=.8, mew=0)
        bare(a, f"{100 * f:.0f}% of the variance"); a.set(aspect="equal", xlim=(-4.6, 4.6), ylim=(-3.2, 3.2))
    save(fig, "pro_projection")


def fig_scaling():
    X, r, n = read("wines"); print(X.shape, "standard deviations", dict(zip(n, X.std(0, ddof=1).round(2)))); Z = (X - X.mean(0)) / X.std(0, ddof=1)
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.5), layout="constrained")
    for a, D, t in zip(ax, (X, Z), ("in the original units", "with standard deviation 1")):
        Y, V, l = components(D, 2); s = np.sign(V[np.abs(V).argmax(0), [0, 1]]); Y, V = Y * s, V * s
        print(t, "fractions", (l / l.sum())[:4].round(4), "cumulative", (l / l.sum()).cumsum()[[1, 2]].round(4), "\n ", {m: v.round(2).tolist() for m, v in zip(n, V)}); print("  neighbors shared with Z", shared_neighbors(Z, Y).mean().round(3))
        for k, m in enumerate("o^s"): a.plot(*Y[r == f"c{k + 1}"].T, m, ms=2.6, color=colors[k], alpha=.7, mew=0)
        R = .8 * abs(Y).max(0) if D is X else np.full(2, 5.2)
        for j, m in enumerate(n):
            if np.hypot(*V[j]) > .37 and m != "phenols":
                a.annotate("", R * V[j], (0, 0), arrowprops=dict(arrowstyle="->", lw=.9, shrinkA=0, shrinkB=0)); a.text(*(R * V[j] * 1.14), {"od280": "OD280"}.get(m, m), fontsize=7, ha="center", va="center", bbox=dict(fc="w", ec="none", alpha=.75, pad=.4))
        a.set_title(t); a.set(xlabel="component 1", ylabel="component 2"); a.locator_params(nbins=5)
    save(fig, "pro_scaling")


def fig_anything():
    g = np.random.default_rng(1); n, p = 200, 400; X = g.standard_normal((n, p)); X -= X.mean(0); Y, V, l = components(X, 2); print("largest variance", l[0].round(2), "Marchenko-Pastur", round((1 + np.sqrt(p / n))**2, 2), "fraction in 2", (l[:2].sum() / l.sum()).round(4))
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False); u = np.linspace(.18 * np.pi, .82 * np.pi, 44) + np.pi
    eyes = np.array([[-.36, .34], [.36, .34]])[np.arange(36) % 2] + .055 * g.standard_normal((36, 2)); target = np.concatenate([np.c_[np.cos(t), np.sin(t)], .58 * np.c_[np.cos(u), np.sin(u)], eyes]); target -= target.mean(0)
    A = np.linalg.pinv(X) @ target; F = X @ A; print("error", abs(F - target).max(), "columns of A: norms", np.linalg.norm(A, axis=0).round(3), "cosine", (A[:, 0] @ A[:, 1] / np.linalg.norm(A[:, 0]) / np.linalg.norm(A[:, 1])).round(3)); Q = np.linalg.qr(A)[0]; Fq = X @ Q; print("fraction of the variance in the second projection", ((Fq**2).sum() / (X**2).sum()).round(5), "expected at random", 2 / p); d = pdist(X); print("distances: mean, std/mean, min/max", d.mean().round(2), (d.std() / d.mean()).round(4), (d.min() / d.max()).round(3))
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained")
    for a, Z, m in zip(ax, (X[:, :2], Y, F), ("two columns", "two components", "two other directions")): a.plot(*Z.T, "o", ms=2, color=colors[0], mew=0); bare(a, m); a.set_aspect("equal"); q = abs(Z).max() * 1.08; a.set(xlim=(-q, q), ylim=(-q, q))
    save(fig, "pro_anything")


def great_circle(P, R=6371.):
    """Great-circle distances, in km."""
    a, b = np.radians(P).T; u = np.c_[np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]; return R * 2 * np.arcsin(np.clip(np.linalg.norm(u[:, None] - u, axis=-1) / 2, 0, 1))


def fig_capitals():
    names = list(CAPITALS); P = np.array(list(CAPITALS.values())); D = great_circle(P); Y, a = positions(D, 2); print("eigenvalues / largest", (a / a[0]).round(5)); c = P.mean(0); Z = np.c_[(P[:, 1] - c[1]) * np.cos(np.radians(c[0])), P[:, 0] - c[0]] * np.pi / 180 * 6371; Y = procrustes(Y, Z); E = abs(squareform(pdist(Y)) - D); i = np.triu_indices(len(D), 1); print("error of the distances: median, maximum (km)", np.median(E[i]).round(1), E[i].max().round(1), "pair", [names[k] for k in np.unravel_index(E.argmax(), E.shape)], "largest distance", D.max().round(0), "largest relative error", (E[i] / D[i]).max().round(4))
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.7), layout="constrained", width_ratios=(1.45, 1)); b = ax[0]; b.plot(*(Y.T / 1000), "o", ms=3, color=colors[0])
    side = {"João Pessoa": (4, 1, "left"), "Recife": (4, -3, "left"), "Natal": (4, 2, "left"), "Maceió": (4, -5, "left"), "Aracaju": (4, -5, "left"), "São Paulo": (-4, 1, "right"), "Belo Horizonte": (-4, 1, "right"), "Belém": (4, -4, "left"), "Teresina": (-4, -5, "right"), "Brasília": (4, 2, "left"), "Goiânia": (-4, -6, "right")}
    for m, y in zip(names, Y / 1000): dx, dy, h = side.get(m, (4, -2, "left")); b.annotate(m, y, (dx, dy), textcoords="offset points", fontsize=5.8, ha=h)
    b.set(aspect="equal", xlabel="km / 1000", xlim=(-2.2, 2.5)); b.spines[:].set_visible(False); b.set_yticks([]); b.set_xticks([-2, -1, 0, 1, 2]); b.set_title("positions from the distances"); b = ax[1]; b.axhline(0, color=".7", lw=.6); b.plot(np.arange(1, 28), a / a[0], "o", ms=3, color=colors[1]); b.set(xlabel="rank"); b.set_yscale("symlog", linthresh=.001); b.set_yticks([1, .1, .01, .001, 0, -.001, -.01], ["1", "0.1", "0.01", "0.001", "0", "−0.001", "−0.01"]); b.minorticks_off(); b.set_title("eigenvalues / largest")
    save(fig, "pro_capitals")


def fig_spectrum():
    X, r, _ = read("digits"); l = components(X, 1)[2]; q = parallel_analysis(X); m = int(np.argmax(l < q)); f = l.cumsum() / l.sum(); print(X.shape, "above chance", m, "fraction", f[m - 1].round(3), "90% at", int((f < .9).sum()) + 1, "constant columns", (X.std(0) == 0).sum())
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.1), layout="constrained", width_ratios=(1, 1.1)); a = ax[0]; a.plot(np.arange(1, 41), l[:40], "o-", ms=2.5, lw=.8, color=colors[0], label="digits"); a.plot(np.arange(1, 41), q[:40], "--", lw=1, color=colors[1], label="shuffled columns"); a.legend(fontsize=7); a.set(xlabel="component", ylabel="variance", ylim=(0, None)); a = ax[1]; Y = components(X, 2)[0]; print("fraction in 2", f[1].round(3))
    for k in range(10): c = plt.cm.tab10(k); a.plot(*Y[r == str(k)].T, "o", ms=1.6, color=c, alpha=.35, mew=0); a.text(*np.median(Y[r == str(k)], 0), str(k), color=np.array(c[:3]) * .6, fontsize=11, ha="center", va="center", weight="bold")
    bare(a, "two components"); a.set_aspect("equal"); save(fig, "pro_spectrum")


def tab_dimension():
    X = read("digits")[0]; d = pdist(X); _, _, l = components(X, 1); f = l.cumsum() / l.sum(); C = components(X, 64)[0]
    for k in (2, 5, 10, 20, 40, 64):
        s = [k, f[k - 1].round(3)]
        for Y in (C[:, :k], random_projection(X, k)): e = pdist(Y) / d; s += [np.quantile(e, [.05, .5, .95]).round(2).tolist(), shared_neighbors(X, Y).mean().round(3)]
        print(*s)


def fig_random():
    X = read("digits")[0]; d = pdist(X); fig, a = plt.subplots(figsize=(.72 * WIDTH, 1.75), layout="constrained"); n = len(X)
    for k, c in zip((2, 20, 200, 1000), colors + ["k"]):
        e = (pdist(random_projection(X, k, 1)) / d)**2; print(k, "central 95%", np.quantile(e, [.025, .975]).round(3), "extremes", e.min().round(3), e.max().round(3)); a.hist(np.sqrt(e), np.linspace(0, 2.5, 126), density=True, histtype="step", color=c, lw=1.1)
        a.text({2: .32, 20: .72, 200: 1.09, 1000: 1.035}[k], {2: .95, 20: 2.7, 200: 5.8, 1000: 12}[k], f"$k={k}$", color=c, fontsize=8, ha="left" if k > 20 else "right")
    a.set(xlabel="distance in the projection / distance in the data", yticks=[], xlim=(0, 2.5)); a.spines["left"].set_visible(False); print("k of the theorem", {(m, e): int(np.ceil(2 * np.log(m) / (e**2 / 4 - e**3 / 6))) for m in (1000, n, 10**6) for e in (.1, .2, .5)}); save(fig, "pro_random")


def tab_noise():
    g = np.random.default_rng(0); n = 100
    for p in (2, 10, 50, 100, 1000):
        s = []
        for _ in range(200 if p < 1000 else 40):
            z = g.standard_normal((n, p)); Z = z.copy(); Z[:, 0] *= np.sqrt(3); a = components(z, 1)[2][0]; _, V, b = components(Z, 1); s.append((a, b[0], np.degrees(np.arccos(abs(V[0, 0])))))
        print(p, "noise", np.mean(s, 0).round(2), "(1+root(p/n))^2", round((1 + np.sqrt(p / n))**2, 2))


if __name__ == "__main__":
    F = [fig_projection, fig_scaling, fig_anything, tab_noise, fig_capitals, fig_spectrum, tab_dimension, fig_random]
    main({f.__name__: f for f in F}, F)
