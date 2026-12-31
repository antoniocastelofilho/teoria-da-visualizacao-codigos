"""Gera as figuras e os números das tabelas do capítulo 22."""
from figuras_base import *
from dependencia import dependencia
from shapley import shapley
from auc import auc
from envoltoria import envoltoria
from figuras_cap17 import le
from garimpo import aplica, garimpo
from kmedias import kmedias
from lupa import lupa
from roc import roc


def fig_lupa():
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.65), layout="constrained"); t = np.linspace(-1.1, 1.1, 400); q = np.arange(-1, 1.01, .2); x = np.linspace(-1, 1, 401); M = 4; um = lambda x: M * x / (1 + (M - 1) * abs(x))
    a = ax[0]; a.plot(x, um(x), color=cores[0]); a.plot(x, x, lw=.6, color=".6"); a.set_aspect("equal"); a.set_xticks([-1, 0, 1]); a.set_yticks([-1, 0, 1]); a.set_title("$g(x)$, $M=4$")
    for a, f, n in ((ax[1], lambda X: um(X), "eixos separados"), (ax[2], lambda X: lupa(X, np.zeros(2), M), "radial")):
        u = np.linspace(-1, 1, 400)
        for c in q:
            for X in (np.c_[u, 0 * u + c], np.c_[0 * u + c, u]): a.plot(*f(X).T, color=".35", lw=.6)
        g = np.random.default_rng(0); X = .12 * g.standard_normal((40, 2)); a.plot(*f(X).T, ".", ms=2.5, color=cores[1]); a.set_aspect("equal"); limpa(a, n)
    salva(fig, "int_lupa")


def ruido(g, n=1000, v=6, b=10):
    return g.integers(b, size=(n, v)), g.integers(2, size=n)


def fig_garimpo():
    L = []; exemplo = None
    for s in range(200):
        g = np.random.default_rng(s); K, y = ruido(g); K2, y2 = ruido(g); z, f, m = garimpo(K, y, 10, 50); d, e = aplica(K, f), aplica(K2, f); L.append((y[d].mean(), y2[e].mean(), z, m, d.sum())); exemplo = exemplo or (f, d.sum(), y[d].mean(), y2[e].mean())
    L = np.array(L); print("primeiro", exemplo, "filtros", L[:, 3].mean(), "cota", np.sqrt(2 * np.log(L[:, 3].mean())), "z máx médio", L[:, 2].mean(), "taxa média achada", L[:, 0].mean(), "na reserva", L[:, 1].mean(), "menor taxa achada", L[:, 0].min(), "tamanho mediano", np.median(L[:, 4]), "reserva: fração acima da taxa crítica de 5%", (L[:, 1] > .5 + 1.645 * .5 / np.sqrt(L[:, 4])).mean())
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 1.9), layout="constrained"); a = ax[0]; h = np.arange(.2, 1.01, .025); a.hist(L[:, 1], h, color=".7", label="na reserva"); a.hist(L[:, 0], h, color=cores[1], label="na exploração"); a.axvline(.5, color="k", lw=.7); a.set_xlabel("taxa de respostas positivas no subgrupo"); a.set_ylabel("repetições"); a.set_ylim(0, 66); a.legend(fontsize=7.5, loc="upper left")
    a = ax[1]; m = np.unique(np.geomspace(2, 1e5, 40).astype(int)); g = np.random.default_rng(1); Z = np.maximum.accumulate(g.standard_normal((200, 100000)), 1); a.semilogx(m, Z[:, m - 1].mean(0), color=cores[0], label="média do maior"); a.semilogx(m, np.sqrt(2 * np.log(m)), "--", color=".4", label="$\\sqrt{2\\ln m}$"); a.set_xlabel("número $m$ de olhares"); a.set_ylabel("desvios padrão"); a.legend(fontsize=7.5); salva(fig, "int_garimpo")


def inicios(X, k, g):
    """Centros sorteados com probabilidade proporcional ao quadrado da distância (k-means++)."""
    C = [X[g.integers(len(X))]]
    for _ in range(k - 1): d = ((X[:, None] - np.array(C))**2).sum(-1).min(1); C.append(X[g.choice(len(X), p=d / d.sum())])
    return np.array(C)


def fig_kmedias():
    g = np.random.default_rng(4); X = g.random((1500, 2)); fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained", width_ratios=[1, 1, 1.3]); tons = np.array(["#0072B2", "#B85C00", "#007A5A", "#CC79A7", "#E69F00"])
    for a, k in zip(ax, (3, 5)): r, C, E = min((kmedias(X, inicios(X, k, g)) for _ in range(5)), key=lambda t: t[2]); a.scatter(*X.T, c=tons[r], s=1.5, lw=0); a.plot(*C.T, "k+", ms=5); a.set_aspect("equal"); limpa(a, f"$k={k}$")
    a = ax[2]; ks = np.arange(1, 13)
    for d, c in ((1, cores[0]), (2, cores[1]), (10, cores[2])): X = g.random((1500, d)); E = np.array([min(kmedias(X, inicios(X, k, g))[2] for _ in range(4)) for k in ks]); a.plot(ks, E / E[0], "o-", ms=2.5, lw=.8, color=c); a.text(12.4, E[-1] / E[0], f"${d}$", color=c, va="center"); print(d, (E / E[0]).round(3), "k^(-2/d)", (ks**(-2. / d)).round(3)[[1, 3, 11]])
    a.set_xlabel("$k$"); a.set_ylabel("energia relativa"); a.set_ylim(-.03, 1.03); a.set_title("dimensões 1, 2 e 10"); salva(fig, "int_kmedias")


def tab_digitos():
    from scipy.optimize import linear_sum_assignment
    X, r, _ = le("digitos.csv"); y = r.astype(int); g = np.random.default_rng(0); L = []
    for _ in range(50):
        q, C, E = kmedias(X, X[g.choice(len(X), 10, False)]); T = np.zeros((10, 10), int); np.add.at(T, (q, y), 1); i, j = linear_sum_assignment(-T); L.append((E, T[i, j].sum() / len(y), q))
    e = np.array([l[0] for l in L]); a = np.array([l[1] for l in L]); print("energia min, mediana, max", e.min(), np.median(e), e.max(), "relativas", np.median(e) / e.min(), e.max() / e.min(), "acordo na menor energia", a[e.argmin()], "acordo min max", a.min(), a.max(), "corr", np.corrcoef(e, a)[0, 1], "energia total", ((X - X.mean(0))**2).sum())


def notas_digitos():
    """Nota linear (mínimos quadrados com penalidade) para o algarismo 8, em itens que não entraram no ajuste."""
    X, r, _ = le("digitos.csv"); y = (r == "8") * 1; g = np.random.default_rng(0); o = g.permutation(len(X)); a, b = o[:400], o[400:]; m = X[a].mean(0); Z = X - m; w = np.linalg.solve(Z[a].T @ Z[a] + 2000 * np.eye(64), Z[a].T @ (y[a] - y[a].mean())); return Z[b] @ w, y[b]


def fig_roc():
    s, y = notas_digitos(); f, v = roc(s, y); h = envoltoria(f, v); print("itens", len(y), "positivos", y.sum(), "AUC", auc(s, y), "pontos", len(f), "na envoltória", len(h)); k = np.flatnonzero(v >= .9)[0]; print("limiar com v>=0.9: f", f[k], "v", v[k])
    for p in (y.mean(), .01, .001): print("prevalência", round(p, 4), "precisão", p * v[k] / (p * v[k] + (1 - p) * f[k]), "custo: razão -> inclinação", (1 - p) / p)
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 1.95), layout="constrained"); a = ax[0]; a.plot(f, v, color=cores[0], lw=1.2); a.plot(f[h], v[h], "--", color=cores[1], lw=.9); a.plot([0, 1], [0, 1], color=".7", lw=.6); a.plot(f[k], v[k], "ko", ms=3.5); a.set_xlabel("falsos positivos"); a.set_ylabel("verdadeiros positivos"); a.set_aspect("equal"); a = ax[1]
    for p, c in ((.1, cores[0]), (.01, cores[1]), (.001, cores[2])): m = v > 0; a.plot(v[m], p * v[m] / (p * v[m] + (1 - p) * f[m]), color=c, lw=1.1, label=f"${str(p).replace('.', '{,}')}$")
    a.axvline(v[k], color=".6", lw=.6); a.set_xlabel("verdadeiros positivos"); a.set_ylabel("precisão"); a.legend(title="fração de positivos", fontsize=7.5, title_fontsize=7.5); a.set_ylim(0, 1.03); salva(fig, "int_roc")


def fig_explica():
    g = np.random.default_rng(2); n = 400; u = g.normal(size=n); X = np.c_[u + .15 * g.normal(size=n), u + .15 * g.normal(size=n)]; X = X[abs(X[:, 0] - X[:, 1]) < .5]; f = lambda Z: Z[:, 0]; h = lambda Z: Z[:, 0] - 3 * Z[:, 0] * np.maximum(abs(Z[:, 0] - Z[:, 1]) - .5, 0); t = np.linspace(-2, 2, 41); print("diferença nos dados", abs(f(X) - h(X)).max())
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained"); a = ax[0]; k = g.choice(len(X), 14, False); T, V = np.meshgrid(np.linspace(-2, 2, 9), X[k, 1]); a.plot(T, V, "+", ms=3, mew=.6, color=cores[1]); a.plot(*X.T, ".", ms=2, color=cores[0]); a.set(xlabel="$x_1$", ylabel="$x_2$", title="onde se avalia", xlim=(-2.6, 2.6), ylim=(-2.6, 2.6))
    a = ax[1]
    for F, c, l in ((f, cores[0], "$f$"), (h, cores[1], "$f'$")): a.plot(t, dependencia(F, X, 0, t)[1], color=c, label=l)
    a.set(xlabel="$x_1$", title="dois modelos"); a.legend(fontsize=8); Z = np.c_[g.uniform(-1, 1, 400), g.choice([-1., 1.], 400)]; C, m = dependencia(lambda Z: Z.prod(1), Z, 0, np.linspace(-1, 1, 11)); a = ax[2]; a.plot(np.linspace(-1, 1, 11), C[:40].T, color=".7", lw=.5); a.plot(np.linspace(-1, 1, 11), m, color=cores[0], lw=1.6); a.set(xlabel="$x_1$", title="por item e média"); salva(fig, "int_explica")
    v = {frozenset(): 0, frozenset({0}): 80, frozenset({1}): 60, frozenset({2}): 0, frozenset({0, 1}): 90, frozenset({0, 2}): 80, frozenset({1, 2}): 60, frozenset({0, 1, 2}): 90}; print("jogo", shapley(v.get, 3))


def fig_saliencia():
    X, r, _ = le("digitos.csv"); y = (r == "8") * 1; o = np.random.default_rng(0).permutation(len(X)); a = o[:400]; m = X[a].mean(0); Z = X - m; w = np.linalg.solve(Z[a].T @ Z[a] + 2000 * np.eye(64), Z[a].T @ (y[a] - y[a].mean())); b = [i for i in o[400:] if y[i]][:2]; s = Z @ w; print("notas dos dois 8, média dos 8 e dos outros", s[b], s[o[400:]][y[o[400:]] == 1].mean(), s[o[400:]][y[o[400:]] == 0].mean(), "soma das contribuições", (w * Z[b]).sum(1))
    fig, ax = plt.subplots(1, 5, figsize=(LARG, 1.2), layout="constrained"); C = [w * Z[i] for i in b]; h = max(abs(c).max() for c in C)
    for q, M, t in ((0, X[b[0]], "um 8"), (1, X[b[1]], "outro 8")): ax[q].imshow(M.reshape(8, 8), cmap="Greys"); limpa(ax[q], t)
    ax[2].imshow(w.reshape(8, 8), cmap="RdBu", vmin=-abs(w).max(), vmax=abs(w).max()); limpa(ax[2], "gradiente")
    for q in (0, 1): ax[3 + q].imshow(C[q].reshape(8, 8), cmap="RdBu", vmin=-h, vmax=h); limpa(ax[3 + q], ("contribuições\nno primeiro", "contribuições\nno segundo")[q])
    salva(fig, "int_saliencia")


if __name__ == "__main__":
    F = [fig_lupa, fig_garimpo, fig_kmedias, tab_digitos, fig_roc, fig_explica, fig_saliencia]
    principal({f.__name__: f for f in F}, F)
