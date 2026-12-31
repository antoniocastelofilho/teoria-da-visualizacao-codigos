"""Gera as figuras e os números das tabelas do capítulo 16."""
from figuras_base import *
from andrews import andrews
from figuras_cap17 import le
from melhor_ordem import melhor_ordem
from ordens_eixos import ordens_eixos
from seriacao import seriacao
from trocas import trocas


def vinhos():
    X, r, n = le("vinhos.csv"); return (X - X.mean(0)) / X.std(0), r, [q.replace("_", " ") for q in n]


def fig_paridade():
    g = np.random.default_rng(1); X = g.random((1500, 3)); X[:, 2] = (-X[:, 0] - X[:, 1]) % 1; fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.75), layout="constrained")
    for a, (i, j) in zip(ax, ((0, 1), (0, 2), (1, 2))): a.plot(X[:, i], X[:, j], ".", ms=1.2, color=cores[0]); a.set_xlabel(f"$x_{i + 1}$"); a.set_ylabel(f"$x_{j + 1}$", labelpad=1); print(i, j, "correlação", np.corrcoef(X[:, i], X[:, j])[0, 1].round(3))
    a = ax[3]; a.plot(X[:, 0] - X[:, 1], X.sum(1), ".", ms=1.2, color=cores[1]); a.set_xlabel("$x_1-x_2$"); a.set_ylabel("$x_1+x_2+x_3$", labelpad=1); a.set_yticks([0, 1, 2, 3])
    for a in ax: a.set_xticks([]); a.set_box_aspect(1)
    for a in ax[:3]: a.set_yticks([])
    salva(fig, "mul_paridade")


def fig_dualidade():
    fig, ax = plt.subplots(2, 4, figsize=(LARG, 2.7), layout="constrained"); g = np.random.default_rng(3); u = np.linspace(.05, .95, 12); L = [(-1, 1), (-.5, .8), (.4, .3), (1, .05)]
    for k, (m, c) in enumerate(L):
        a, b = ax[:, k]; v = m * u + c; a.plot(u, v, "o", ms=2.5, color=cores[0]); a.set_xlim(0, 1); a.set_ylim(0, 1); a.set_xticks([]); a.set_yticks([]); a.set_title("$m=" + str(m).replace(".", "{,}") + "$"); a.set_box_aspect(1); t = np.array([-.15, 2.1])
        for p, q in zip(u, v): b.plot(t, p + (q - p) * t, color=cores[0], lw=.5)
        for x in (0, 1): b.axvline(x, color="k", lw=.9)
        b.set_xlim(-.1, 2); b.set_ylim(-.1, 1.15); b.axis("off")
        if m != 1: b.plot(1 / (1 - m), c / (1 - m), "o", ms=4, color=cores[1])
    salva(fig, "mul_dualidade")


def paralelas(a, X, r, o, nomes):
    Z = (X - X.min(0)) / np.ptp(X, axis=0)
    for i in np.random.default_rng(0).permutation(len(X)): a.plot(range(len(o)), Z[i, o], color=cores[int(np.searchsorted(np.unique(r), r[i]))], lw=.35, alpha=.55)
    a.set_xticks(range(len(o)), [nomes[j] for j in o], fontsize=5.6, rotation=20); a.set_yticks([]); a.set_xlim(0, len(o) - 1); a.grid(axis="x", color=".4", lw=.6)
    for s in a.spines.values(): s.set_visible(False)


def fig_vinhos():
    X, r, n = vinhos(); d = 13; T = np.array([[trocas(X[:, i], X[:, j]) for j in range(d)] for i in range(d)]); N = np.array([[trocas(X[:, i], -X[:, j]) for j in range(d)] for i in range(d)]); f = lambda C, q: sum(C[a, b] for a, b in zip(q, q[1:])); m = np.minimum(T, N); a = melhor_ordem(T); o = melhor_ordem(m); g = np.random.default_rng(0); A = [f(T, g.permutation(d)) for _ in range(2000)]; print("cruzamentos: arquivo", f(T, range(d)), "melhor ordem", f(T, a), "arquivo com inversões", f(m, range(d)), "melhor com inversões", f(m, o), "ao acaso", np.quantile(A, [.05, .5, .95])); s = np.ones(d)
    for i in range(1, d): s[o[i]] = s[o[i - 1]] * (1 if T[o[i - 1], o[i]] <= N[o[i - 1], o[i]] else -1)
    s = s * (1 if s.sum() > 0 else -1); print("conferência", sum(trocas(X[:, a] * s[a], X[:, b] * s[b]) for a, b in zip(o, o[1:])), "invertidas", [n[j] for j in range(d) if s[j] < 0]); fig, ax = plt.subplots(2, 1, figsize=(LARG, 3.3), layout="constrained"); paralelas(ax[0], X, r, np.arange(d), n); paralelas(ax[1], X * s, r, o, [("$-$ " if s[j] < 0 else "") + n[j] for j in range(d)]); ax[0].set_title("ordem do arquivo"); ax[1].set_title("melhor ordem, com colunas invertidas"); salva(fig, "mul_vinhos")


def fig_andrews():
    X, r, n = vinhos(); t = np.linspace(-np.pi, np.pi, 300); V = np.linalg.svd(X, full_matrices=False)[2]; fig = plt.figure(figsize=(LARG, 1.95), layout="constrained"); gs = fig.add_gridspec(1, 4, width_ratios=(1.35, 1.35, .8, .8))
    for k, (Z, q) in enumerate(((X, "colunas do arquivo"), (X @ V.T, "componentes principais"))):
        a = fig.add_subplot(gs[k]); Y = andrews(Z, t)
        for i in np.random.default_rng(0).permutation(178): a.plot(t, Y[i], color=cores[int(np.searchsorted(np.unique(r), r[i]))], lw=.3, alpha=.5)
        a.set_title(q); a.set_yticks([]); a.set_xticks([-np.pi, 0, np.pi], ["$-\\pi$", "$0$", "$\\pi$"])
    v = np.array([1, .2, 1, .2, 1, .2])
    for k, o in enumerate(([0, 1, 2, 3, 4, 5], [0, 2, 4, 1, 3, 5])): a = fig.add_subplot(gs[2 + k], projection="polar"); u = np.arange(7) * np.pi / 3; w = np.r_[v[o], v[o][0]]; a.fill(u, w, color=cores[0], alpha=.35); a.plot(u, w, color=cores[0], lw=.9); a.set_xticks(u[:6], [str(j + 1) for j in o]); a.set_yticks([]); a.set_ylim(0, 1); a.tick_params(pad=-4); print("área", (np.sin(np.pi / 3) / 2 * (w[:-1] * w[1:]).sum()).round(3))
    salva(fig, "mul_andrews")


def fig_seriacao():
    g = np.random.default_rng(2); X, r, n = vinhos(); p = g.permutation(178); D = ((X[p][:, None] - X[p])**2).sum(2); S = np.exp(-D / (.1 * np.median(D))); o = seriacao(S); S = np.exp(-D / np.median(D)); u = np.sort(g.random(178)); R = np.exp(-abs(u[:, None] - u) * 5)[p][:, p]; q = seriacao(R); fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.45), layout="constrained")
    for a, (M, t) in zip(ax, ((R, "pontos em uma reta"), (R[q][:, q], "ordem espectral"), (S, "vinhos"), (S[o][:, o], "ordem espectral"))): a.imshow(M, cmap="Blues", interpolation="nearest"); a.set_title(t, fontsize=8); a.set_xticks([]); a.set_yticks([])
    z = u[p][q]; print("recuperou a ordem:", (np.diff(z) > 0).all() or (np.diff(z) < 0).all()); w = r[p][o]; print("trocas de cultivar na ordem", (w[1:] != w[:-1]).sum(), "ao acaso", (r[p][1:] != r[p][:-1]).sum()); salva(fig, "mul_seriacao")


def perda(H): return .1 + (H[:, 0] - .37)**2 * 3 + .8 * (H[:, 1] - .62)**2 + .02 * np.sin(9 * H[:, 2:]).sum(1) / H.shape[1]


def fig_busca():
    g = np.random.default_rng(5); d = 4; k = 3; G = (np.stack(np.meshgrid(*[np.arange(k)] * d), -1).reshape(-1, d) + .5) / k; A = g.random((k**d, d)); fig = plt.figure(figsize=(LARG, 2), layout="constrained"); gs = fig.add_gridspec(1, 3, width_ratios=(1, 1, 1.6))
    for j, (H, t) in enumerate(((G, "grade"), (A, "ao acaso"))): a = fig.add_subplot(gs[j]); u = np.linspace(0, 1, 80); U, V = np.meshgrid(u, u); a.contour(U, V, perda(np.c_[U.ravel(), V.ravel(), np.full((6400, 2), .5)]).reshape(80, 80), 7, colors=".8", linewidths=.5); a.plot(H[:, 0], H[:, 1], "o", ms=2.6, color=cores[0]); a.set_title(t); a.set_xlabel("$h_1$"); a.set_ylabel("$h_2$", labelpad=1); a.set_xticks([]); a.set_yticks([]); a.set_box_aspect(1); print(t, len(H), "melhor", perda(H).min().round(4))
    a = fig.add_subplot(gs[2]); y = perda(A); o = np.argsort(-y); Z = np.c_[A, (y - y.min()) / np.ptp(y)]; m = y <= np.sort(y)[7]
    for i in o: a.plot(range(d + 1), Z[i], color=cores[1] if m[i] else ".75", lw=1 if m[i] else .4)
    a.set_xticks(range(d + 1), ["$h_1$", "$h_2$", "$h_3$", "$h_4$", "perda"]); a.set_yticks([]); a.grid(axis="x", color=".4", lw=.6); a.set_title("as oito melhores tentativas"); salva(fig, "mul_busca")


def tab_busca():
    """Faixa boa: h1 e h2 em intervalos de comprimento 0,2 em lugar qualquer."""
    g = np.random.default_rng(6); R = 4000
    for d in (2, 4, 6):
        k = {2: 8, 4: 3, 6: 2}[d]; n = k**d; G = (np.stack(np.meshgrid(*[np.arange(k)] * d), -1).reshape(-1, d) + .5) / k; c = g.random((R, 2)) * .8; e = lambda H, c: ((H[:, :2] >= c) & (H[:, :2] <= c + .2)).all(1).any(); print(d, n, "grade", np.mean([e(G, q) for q in c]).round(2), "acaso", np.mean([e(g.random((n, 2)), q) for q in c]).round(2), "fórmula", round(1 - .96**n, 2))


if __name__ == "__main__":
    F = [fig_paridade, fig_dualidade, fig_vinhos, fig_andrews, fig_seriacao, fig_busca, tab_busca]
    principal({f.__name__: f for f in F}, F)
