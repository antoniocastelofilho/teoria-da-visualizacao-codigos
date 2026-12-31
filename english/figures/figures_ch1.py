"""Generates the figures and the numbers in the tables of Chapter 1."""
from itertools import permutations, product
from figures_base import *
from auc import auc
from occupancy import occupancy
from check_figure import check_figure


def fig_bars():
    p = np.array([.91, .93])
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained")
    for a, y, lim, t in zip(ax, (p, p, 1 - p), ((.90, .935), (0, 1), (0, .1)),
                            ("accuracy, from 0.90", "accuracy, from 0", "error, from 0")):
        a.bar(["A", "B"], y, color=colors[:2], width=.6)
        a.set_ylim(lim); a.set_title(t); a.tick_params(axis="x", length=0)
        a.set_yticks(np.linspace(lim[0], lim[1], 3) if lim[1] != .935 else [.90, .91, .92, .93])
        a.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}")
    save(fig, "fig_bars")


def fig_occupancy():
    g = np.random.default_rng(1)
    def cloud(n):
        x = np.where(g.random((n, 1)) < .85, g.normal([.42, .5], .11, (n, 2)), g.normal([.68, .5], .035, (n, 2)))
        return x[((x >= 0) & (x < 1)).all(1)]
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained")
    for a, n in zip(ax, (400, 40000)):
        x = cloud(n)
        a.plot(*x.T, "o", ms=1.6, mew=0, color=colors[0], rasterized=True)
        a.set_title(f"{len(x) // 100 * 100:,} points")
    n, _ = occupancy(x, (60, 60))
    ax[2].imshow(n.T, origin="lower", extent=(0, 1, 0, 1), cmap="Blues", interpolation="nearest")
    ax[2].set_title("count per cell")
    for a in ax:
        a.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], aspect="equal")
        a.spines[:].set_visible(True)
    save(fig, "fig_occupancy")


def fig_confusion():
    g = np.random.default_rng(4)
    groups = np.repeat([0, 1, 2], [3, 3, 2])
    C = np.where(groups[:, None] == groups, .22, .01) + .03 * g.random((8, 8))
    C[np.diag_indices(8)] = .6
    C /= C.sum(1, keepdims=True)
    o = np.array([5, 0, 7, 3, 1, 6, 4, 2])
    fig, ax = plt.subplots(1, 2, figsize=(3.6, 1.8), layout="constrained")
    for a, q, t in zip(ax, (o, np.arange(8)), ("file order", "classes grouped")):
        a.imshow(C[np.ix_(q, q)], cmap="Blues", vmin=0)
        names = ["abcdefgh"[k] for k in np.argsort(o)[q]]
        a.set_xticks(range(8), names); a.set_yticks(range(8), names); a.tick_params(length=0)
        a.spines[:].set_visible(False); a.set_title(t)
    save(fig, "fig_confusion")


def tab_scores():
    g = np.random.default_rng(0)
    n = 4000
    p = g.beta(1.2, 1.8, n)
    y = (g.random(n) < p).astype(int)
    for name, q in (("p", p), ("p^2", p**2), ("root", p**.5), ("rank", (p.argsort().argsort() + .5) / n)):
        print(f"{name:6s} AUC {auc(q, y):.3f} accuracy {((q > .5) == y).mean():.3f} Brier {((q - y)**2).mean():.3f}"
              f" mean {q.mean():.3f}")
    print("positive rate", y.mean())


def tab_checks():
    ex = [tuple(zip(o, (dict(zip("ABC", v))[k] for k in o))) for v in product((1, 2, 3), repeat=3) for o in permutations("ABC")]
    figs = {"in file order, with names": lambda t: t,
            "by decreasing value, ties in file order": lambda t: tuple(sorted(t, key=lambda c: -c[1])),
            "by decreasing value, ties by name": lambda t: tuple(sorted(t, key=lambda c: (-c[1], c[0]))),
            "no names, by value": lambda t: tuple(sorted(v for _, v in t)),
            "fraction of the total, by name": lambda t: tuple(sorted((k, round(v / sum(w for _, w in t), 9)) for k, v in t))}
    print(len(ex), "representations", len(ex) * (len(ex) - 1) // 2, "pairs; same data:", 27 * 15)
    for name, f in figs.items():
        print(name, check_figure(ex, frozenset, f))


def tab_occupancy():
    g = np.random.default_rng(0)
    shape = (300, 200)
    N = 60000
    for n in (10**3, 10**4, 10**5, 10**6):
        u = g.random((n, 2))
        z = g.normal(.5, .1, (n, 2)) % 1
        theory = 1 - N * -np.expm1(n * np.log1p(-1 / N)) / n
        print(n, f"theory {theory:.4f} uniform {occupancy(u, shape)[1]:.4f} normal {occupancy(z, shape)[1]:.4f}")


if __name__ == "__main__":
    main(globals(), [fig_bars, fig_occupancy, fig_confusion, tab_scores, tab_checks, tab_occupancy])
