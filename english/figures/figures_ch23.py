"""Generates the figures and the numbers in the tables of Chapter 23."""
from figures_base import *
from scipy.stats import binom, norm
from bradley import bradley
from lineup import lineup
from figures_ch17 import read
from permutation_test import permutation_test
from williams import williams


def fig_lineup():
    X, r, n = read("wines"); C = np.corrcoef(X.T); print("correlations", {(n[i], n[j]): round(C[i, j], 2) for i in range(13) for j in range(i) if .2 < abs(C[i, j]) < .32}); g = np.random.default_rng(12)
    x, y = X[:, n.index("alcohol")], X[:, n.index("ash")]; print("r", np.corrcoef(x, y)[0, 1]); F, k = lineup(x, y, 12, g); print("place", k + 1, "correlations of the lineup", [round(np.corrcoef(*q)[0, 1], 2) for q in F])
    fig, ax = plt.subplots(2, 6, figsize=(WIDTH, 1.95), layout="constrained")
    for i, (a, q) in enumerate(zip(ax.flat, F)): a.plot(*q, ".", ms=1.5, color=colors[0]); a.set_xticks([]); a.set_yticks([]); a.set_title(str(i + 1), fontsize=7.5, pad=2); a.spines[:].set_visible(True); a.spines[:].set_linewidth(.5)
    save(fig, "eval_lineup")


def exaggeration(l, z=1.959964):
    """Power and mean of the significant effect divided by the effect, for an effect of l standard errors."""
    p = norm.sf(z - l) + norm.cdf(-z - l); m = (l * norm.sf(z - l) + norm.pdf(z - l) - l * norm.cdf(-z - l) + norm.pdf(-z - l)) / p; return p, m / l, norm.cdf(-z - l) / p


def fig_sample():
    z = norm.ppf(.975) + norm.ppf(.8); print("(za+zb)^2", z**2); fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 1.9), layout="constrained"); a = ax[0]; d = np.linspace(.2, 1.2, 100)
    a.semilogy(d, 4 * z**2 / d**2, color=colors[1], label="separate groups")
    for h, e in ((.5, "-"), (.8, "--")): a.semilogy(d, 2 * (1 - h) * z**2 / d**2, e, color=colors[0], label=f"same person, $\\rho={str(h)}$"); print(h, [(q, 4 * z**2 / q**2, 2 * (1 - h) * z**2 / q**2) for q in (.2, .5, .8)])
    a.set_yticks([10, 100, 1000], ["10", "100", "1000"]); a.set_xlabel("effect, in standard deviations"); a.set_ylabel("people"); a.legend(fontsize=7); a = ax[1]; l = np.linspace(.3, 4, 200); P, E, S = exaggeration(l); a.plot(P, E, color=colors[0]); a.axhline(1, color=".6", lw=.6); a.set_ylim(0, 6); a.set_xlabel("power"); a.set_ylabel("exaggeration of published effect")
    for q in (.1, .2, .5, .8): i = abs(P - q).argmin(); print("power", q, "exaggeration", E[i].round(2), "wrong sign", S[i].round(3))
    save(fig, "eval_sample")


def tab_study():
    """Simulates a study with 4 figures and an order effect, in fixed, random and Williams order."""
    print("lineup: p-value with 5 people, 2 hits, m=20:", binom.sf(1, 5, 1 / 20), "bound with the same lineup", 5 / (2 * 20)); W = williams(4); print(W + 1); g = np.random.default_rng(0); n, tau = 24, np.array([0, 0, -.3, -.3]); order_effect = -.25 * np.arange(4)
    for name in ("fixed", "random", "Williams"):
        R = []
        for _ in range(4000):
            O = {"fixed": np.tile(np.arange(4), (n, 1)), "random": np.argsort(g.random((n, 4)), 1), "Williams": np.tile(W, (n // 4, 1))}[name]; Y = np.zeros((n, 4)); i = np.arange(n)[:, None]; Y[i, O] = g.normal(0, 1, (n, 1)) + tau[O] + order_effect + g.normal(0, .4, (n, 4)); R.append((Y[:, 1] - Y[:, 0]).mean())
        R = np.array(R); print(name, "estimated difference between figures 2 and 1 (true value 0):", R.mean().round(3), "std", R.std().round(3))
    y = g.normal(.25, .5, 16); print("permutation", permutation_test(y, 9999, g), "mean", y.mean())


def tab_pairs():
    g = np.random.default_rng(5); t = np.array([1., .4, 0, -.5, -.9]); V = np.zeros((5, 5))
    for i in range(5):
        for j in range(i): k = g.binomial(30, 1 / (1 + np.exp(t[j] - t[i]))); V[i, j], V[j, i] = k, 30 - k
    print(V.astype(int), bradley(V).round(2))


if __name__ == "__main__":
    F = [fig_lineup, fig_sample, tab_study, tab_pairs]
    main({f.__name__: f for f in F}, F)
