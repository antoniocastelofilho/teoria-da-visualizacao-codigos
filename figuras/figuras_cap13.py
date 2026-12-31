"""Gera as figuras e os números das tabelas do capítulo 13."""
from figuras_base import *
from falta import falta
from scipy.stats import norm
from calibracao import calibracao
from distancia_quantis import distancia_quantis
from figuras_cap17 import le
from histograma import histograma
from largura import largura
from nucleo import nucleo


def mistura(n, g):
    return np.where(g.random(n) < .5, g.normal(-1.5, .6, n), g.normal(1, .9, n))


def densidade(t):
    return .5 * norm.pdf(t, -1.5, .6) + .5 * norm.pdf(t, 1, .9)


def barras(a, e, d, **k): a.stairs(d, e, fill=True, **k)


def fig_largura():
    x = mistura(150, np.random.default_rng(6)); t = np.linspace(-4, 4.5, 400); fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.5), layout="constrained", sharex=True, sharey=True); print("Freedman-Diaconis", largura(x))
    for a, (h, o, n) in zip(ax, ((.15, 0, "$h=0{,}15$"), (.8, 0, "$h=0{,}8$"), (2.4, 0, "$h=2{,}4$"), (2.4, 1.2, "o mesmo, deslocado"))): e, d = histograma(x, h, o); barras(a, e, d, color="#9ec5e0"); a.plot(t, densidade(t), color=cores[1], lw=.9); a.set_title(n); a.set_yticks([]); a.set_xlim(-4, 4.5)
    salva(fig, "dis_largura")


def erro_hist(x, h, t):
    e, d = histograma(x, h); f = np.r_[0, d, 0][np.searchsorted(e, t, "right")]; return ((f - densidade(t))**2).sum() * (t[1] - t[0])


def fig_taxas():
    g = np.random.default_rng(0); t = np.linspace(-6, 7, 2601); dt = t[1] - t[0]; f = densidade(t); R1 = (np.gradient(f, t)**2).sum() * dt; R2 = (np.gradient(np.gradient(f, t), t)**2).sum() * dt; fig, ax = plt.subplots(1, 2, figsize=(LARG, 1.95), layout="constrained"); a = ax[0]
    hs = np.geomspace(.05, 3, 22); n = 500; X = [mistura(n, g) for _ in range(25)]; H = [np.mean([erro_hist(x, h, t) for x in X]) for h in hs]; K = [np.mean([((nucleo(x, t[::10], h) - f[::10])**2).sum() * 10 * dt for x in X]) for h in hs]; a.loglog(hs, H, "o", ms=2.5, color=cores[0]); a.loglog(hs, 1 / (n * hs) + hs**2 * R1 / 12, color=cores[0], lw=.8); a.loglog(hs, K, "s", ms=2.5, color=cores[1]); a.loglog(hs, 1 / (2 * np.sqrt(np.pi) * n * hs) + hs**4 * R2 / 4, color=cores[1], lw=.8); a.set_xlabel("$h$"); a.set_ylabel("erro médio"); a.set_title("$500$ itens"); a.set_ylim(1e-3, 1); print("melhores h", hs[np.argmin(H)], (6 / R1 / n)**(1 / 3), hs[np.argmin(K)], (1 / (2 * np.sqrt(np.pi)) / R2 / n)**.2)
    a = ax[1]; ns = np.array([50, 200, 800, 3200, 12800]); L = []
    for n in ns: h, k = (6 / R1 / n)**(1 / 3), (1 / (2 * np.sqrt(np.pi)) / R2 / n)**.2; X = [mistura(n, g) for _ in range(20)]; L.append((np.mean([erro_hist(x, h, t) for x in X]), np.mean([((nucleo(x, t[::20], k) - f[::20])**2).sum() * 20 * dt for x in X])))
    L = np.array(L); print(np.c_[ns, L]); print("inclinações", np.polyfit(np.log(ns), np.log(L), 1)[0], "teoria no fim", (3 / 4)**(2 / 3) * R1**(1 / 3) * ns[-1]**(-2 / 3))
    for j, (n_, m, s) in enumerate((("histograma", "o", -2 / 3), ("núcleo", "s", -4 / 5))): a.loglog(ns, L[:, j], m, ms=3.5, color=cores[j], label=n_); a.loglog(ns, L[-1, j] * (ns / ns[-1])**s, lw=.8, color=cores[j])
    a.set_xlabel("itens"); a.set_title("melhor largura"); a.legend(fontsize=7.5); salva(fig, "dis_taxas")


def fig_caixa():
    """Três amostras com os mesmos cinco números: 0, 3, 5, 7, 10."""
    u = (np.arange(500) + .5) / 500; Q = np.array([0, 3, 5, 7, 10.]); S = {"uma moda": [lambda s: 1 - (1 - s)**.5, lambda s: s**.7, lambda s: 1 - (1 - s)**.7, lambda s: 1 - (1 - (1 - (1 - s))**1)**1 if 0 else s**2], "duas modas": [lambda s: s**.3, lambda s: s**3, lambda s: 1 - (1 - s)**3, lambda s: 1 - (1 - s)**.3], "quatro grupos": [lambda s: .45 + .1 * s] * 4}
    S["uma moda"] = [lambda s: s**.5, lambda s: s**.8, lambda s: 1 - (1 - s)**.8, lambda s: 1 - (1 - s)**.5]; fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.6), layout="constrained", sharey=True); ax[0].boxplot([Q] * 3, widths=.5, medianprops={"color": cores[1]}); ax[0].set_xticks([1, 2, 3]); ax[0].set_title("caixas")
    for a, (n, f) in zip(ax[1:], S.items()): x = np.concatenate([Q] + [Q[i] + (Q[i + 1] - Q[i]) * f[i](u) for i in range(4)]); print(n, np.quantile(x, [0, .25, .5, .75, 1]).round(3)); e, d = histograma(x, .5); a.stairs(d, e, fill=True, orientation="horizontal", color="#9ec5e0"); a.set_xticks([]); a.set_title(n)
    salva(fig, "dis_caixa")


def fig_simpson():
    g = np.random.default_rng(2); X, r, n = le("vinhos.csv"); L = []
    for i in range(13):
        for j in range(i): s = [np.polyfit(X[r == k, j], X[r == k, i], 1)[0] for k in np.unique(r)]; t = np.polyfit(X[:, j], X[:, i], 1)[0]; c = [np.corrcoef(X[r == k, j], X[r == k, i])[0, 1] for k in np.unique(r)]; L += [(min(np.abs(c)), n[j], n[i], np.round(c, 2), np.corrcoef(X[:, j], X[:, i])[0, 1].round(2))] if len({np.sign(v) for v in s}) == 1 and np.sign(s[0]) != np.sign(t) else []
    L.sort(key=lambda q: -q[0]); print(*L[:6], sep="\n"); _, u, v, c, t = L[0]; x, y = X[:, n.index(u)], X[:, n.index(v)]; fig, ax = plt.subplots(1, 2, figsize=(LARG * .8, 1.9), layout="constrained", sharey=True)
    for a, cor in zip(ax, (["#777777"] * 3, cores)):
        for k, q in enumerate(np.unique(r)): m = r == q; a.plot(x[m], y[m], ".", ms=3, color=cor[k])
    p = np.polyfit(x, y, 1); w = np.array([x.min(), x.max()]); ax[0].plot(w, np.polyval(p, w), "k", lw=1); ax[0].set_title("todos os vinhos"); ax[1].set_title("por cultivar"); ax[0].set_ylabel(v)
    for k, q in enumerate(np.unique(r)): m = r == q; w = np.array([x[m].min(), x[m].max()]); ax[1].plot(w, np.polyval(np.polyfit(x[m], y[m], 1), w), color=cores[k], lw=1.2)
    for a in ax: a.set_xlabel(u)
    salva(fig, "dis_simpson")


def fig_calibra():
    g = np.random.default_rng(0); caso = lambda n: (lambda p: (p, (g.random(n) < p) * 1.))(g.beta(1.2, 1.8, n)); fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained"); p, y = caso(1000)
    for a, b in zip(ax, (10, 50)): P, Y, n, e = calibracao(p, y, b); a.plot([0, 1], [0, 1], color=".7", lw=.7); a.plot(P, Y, "o-", ms=2.5, lw=.7, color=cores[0]); a.set_title(f"${b}$ classes"); a.set_xlabel("nota"); a.set_aspect("equal"); a.set_xticks([0, 1]); a.set_yticks([0, 1]); print(b, "erro", e)
    ax[0].set_ylabel("fração de positivos"); a = ax[2]; ns = np.array([100, 300, 1000, 3000, 10000])
    for b, c in ((10, cores[0]), (50, cores[1])): E = [np.mean([calibracao(*caso(n), b)[3] for _ in range(100)]) for n in ns]; a.loglog(ns, E, "o", ms=3, color=c, label=f"${b}$"); a.loglog(ns, .5 * np.sqrt(b / ns), color=c, lw=.8); print(b, np.round(E, 4), "cota", np.round(.5 * np.sqrt(b / ns), 4))
    a.set_xlabel("itens"); a.set_title("erro de calibração"); a.legend(title="classes", fontsize=7, title_fontsize=7); salva(fig, "dis_calibra")


def tab_mudanca():
    g = np.random.default_rng(1); x = g.standard_normal(2000)
    for n, y in (("igual", g.standard_normal(2000)), ("deslocada 0,3", g.standard_normal(2000) + .3), ("desvio 1,3", 1.3 * g.standard_normal(2000)), ("5% em 4", np.where(g.random(2000) < .05, 4, g.standard_normal(2000)))): print(n, "área", distancia_quantis(x, y).round(3), "médias", (y.mean() - x.mean()).round(3))


def fig_falta():
    g = np.random.default_rng(5); n = 2000; x = g.uniform(20, 70, n); y = 2 + .06 * (x - 20) + g.normal(0, .7, n); p = 1 / (1 + np.exp(-(3.2 - .1 * (x - 20)))); v = g.random(n) < p; z = np.where(v, y, np.nan); m, c = falta(x, z)
    r = np.corrcoef(y, v)[0, 1]; q = v.mean(); print("média", y.mean(), "observada", m, "corrigida", c, "fração vista", q, "correlação", r, "desvio", y.std(), "fórmula", r * y.std() * np.sqrt((1 - q) / q)); w = np.where(v, y, m); print("desvio dos vistos", y[v].std(), "preenchido", w.std(), "raiz de p", np.sqrt(q), "corr com x: todos, vistos, preenchidos", [round(np.corrcoef(*k)[0, 1], 3) for k in ((x, y), (x[v], y[v]), (x, w))])
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained", width_ratios=[1.25, 1.1, .75]); a = ax[0]; k = np.arange(300); a.plot(x[k][v[k]], y[k][v[k]], ".", ms=2.5, color=cores[0]); a.plot(x[k][~v[k]], 0 * k[~v[k]] - .3, "|", ms=6, mew=.6, color=cores[1]); a.axhline(0, color=".7", lw=.6); a.set_xlabel("$x$"); a.set_ylabel("$y$"); a.set_yticks([0, 2, 4, 6]); a.set_title("faltas à parte")
    a = ax[1]; h = np.arange(-.5, 8, .25); a.hist(w, h, color=cores[1], label="postos na média"); a.hist(y[v], h, color=cores[0], label="vistos"); a.hist(y, h, histtype="step", color="k", lw=.8, label="todos"); a.set_yticks([]); a.set_xlabel("$y$"); a.set_ylim(0, 1000); a.legend(fontsize=7, loc="upper right"); a.set_title("preenchido")
    a = ax[2]; t = g.random((60, 1)); M = np.c_[g.random(60) < .08, t < .3, t < .3, g.random(60) < .15, t < .45]; o = np.lexsort(M.T[[0, 3, 1, 4]]); a.imshow(M[o], cmap=matplotlib.colors.ListedColormap([".88", cores[1]]), aspect="auto", interpolation="nearest"); a.set_xticks(range(5), list("abcde")); a.set_yticks([]); a.set_ylabel("itens"); a.set_title("onde falta"); salva(fig, "dis_falta")


def num_hastes():
    from scipy.stats import norm
    q = norm.ppf(.75); print("fração de normais fora das hastes", 2 * norm.sf(q + 1.5 * 2 * q))


if __name__ == "__main__":
    F = [fig_largura, fig_taxas, fig_caixa, fig_simpson, fig_calibra, tab_mudanca, fig_falta, num_hastes]
    principal({f.__name__: f for f in F}, F)
