"""Gera as figuras e os números das tabelas do capítulo 18."""
from figuras_base import *
from scipy.spatial.distance import pdist, squareform
from componentes import componentes
from figuras_cap17 import le
from geodesicas import geodesicas
from guttman import estresse, guttman
from posicoes import posicoes
from procrustes import procrustes
from qualidade import qualidade
from tsne import tsne
from umap import umap

dist = lambda X: squareform(pdist(X))


def digitos(n=900):
    X, r, _ = le("digitos.csv"); return X[:n], r[:n]


def smacof(D, Y, passos=300, tol=1e-6):
    h = [estresse(D, Y)]
    for _ in range(passos):
        Y = guttman(D, Y); h.append(estresse(D, Y))
        if h[-2] - h[-1] < tol * h[-2]: break
    return Y, np.array(h)


def rolo(n=800, semente=0, ruido=0.):
    """Pontos em uma faixa plana enrolada em R^3; devolve também as coordenadas na faixa."""
    g = np.random.default_rng(semente); t = np.sqrt(g.uniform((1.5 * np.pi)**2, (4.5 * np.pi)**2, n)); h = g.uniform(0, 21, n)
    s = .5 * (t * np.sqrt(1 + t**2) + np.arcsinh(t)); return np.c_[t * np.cos(t), h, t * np.sin(t)] + ruido * g.standard_normal((n, 3)), np.c_[s, h]


def fig_rolo():
    X, S = rolo(); D, F = dist(X), dist(S); fig = plt.figure(figsize=(LARG, 2.75)); a = fig.add_axes([0, .42, .34, .58], projection="3d"); c = S[:, 0]
    a.scatter(X[:, 0], X[:, 1], X[:, 2], c=c, s=2, cmap="viridis", lw=0); a.view_init(12, -75); a.axis("off"); a.set_title("os dados em $\\mathbb{R}^3$", y=.93)
    G = geodesicas(D, 7); i = np.triu_indices(len(D), 1); q = G[i] / F[i]; print("razão grafo/verdadeira: 5%, 50%, 95%, máx", np.quantile(q, [.05, .5, .95, 1]).round(3))
    P = componentes(X, 2)[0]; Y, l = posicoes(G, 2); print("autovalores", (l[:4] / l[0]).round(4), (l[-1] / l[0]).round(4)); Z = procrustes(Y, S); print("erro de posição mediano", np.median(np.linalg.norm(Z - S, axis=1)).round(2), "comprimento", np.ptp(S, 0).round(1))
    for k in (5, 7, 10, 14, 20): G2 = geodesicas(D, k); print("k", k, "máx de d_M/d_G", (F[i] / G2[i]).max().round(1), "conexo", np.isfinite(G2).all())
    G2 = geodesicas(D, 20); Y2 = posicoes(G2, 2)[0]
    for r, Y, t in (([.36, .5, .3, .4], P, "componentes principais"), ([.69, .5, .29, .4], Y2, "Isomap, 20 vizinhos"), ([.02, .02, .96, .33], Z, "Isomap, 7 vizinhos")): a = fig.add_axes(r); a.scatter(*Y.T, c=c, s=2.5, cmap="viridis", lw=0); a.set_aspect("equal"); limpa(a, t)
    salva(fig, "viz_rolo")


def mapas(D, X, semente=0):
    Y0 = componentes(X, 2)[0]; return {"componentes principais": Y0, "estresse": smacof(D, Y0)[0], "Isomap": posicoes(geodesicas(D, 8), 2)[0], "t-SNE": tsne(D, 30, Y0)[0], "UMAP": umap(D, 15, Y0)}


def fig_mapas():
    X, r = digitos(); D = dist(X); M = mapas(D, X); fig, ax = plt.subplots(2, 2, figsize=(LARG, 4.7), layout="constrained"); i = np.triu_indices(len(D), 1)
    for t, Y in M.items():
        E = dist(Y); b = (D[i] @ E[i]) / (E[i] @ E[i]); s = np.sqrt(((D[i] - b * E[i])**2).sum() / (D[i]**2).sum()); print(t, "estresse", s.round(3), "vizinhos, confiabilidade, continuidade", *[q.mean().round(3) for q in qualidade(D, E)], "pearson", np.corrcoef(D[i], E[i])[0, 1].round(3))
    for a, t in zip(ax.flat, ("estresse", "Isomap", "t-SNE", "UMAP")):
        Y = M[t]
        for k in range(10): c = plt.cm.tab10(k); a.plot(*Y[r == str(k)].T, "o", ms=2, color=c, alpha=.5, mew=0); a.text(*np.median(Y[r == str(k)], 0), str(k), color=np.array(c[:3]) * .55, fontsize=12, ha="center", va="center", weight="bold")
        limpa(a, t); a.set_aspect("equal", "datalim")
    salva(fig, "viz_mapas")
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained", sharex=True)
    for a, t in zip(ax, ("componentes principais", "estresse", "t-SNE")):
        E = dist(M[t])[i]; E = E if t != "t-SNE" else E * (D[i] @ E) / (E @ E); a.hexbin(D[i], E, gridsize=45, cmap="Blues", bins="log", mincnt=1, linewidths=0, rasterized=True); m = D.max(); a.plot([0, m], [0, m], color=cores[1], lw=.8); a.set_title(t, fontsize=8); a.set(xlabel="nos dados", xlim=(0, m), ylim=(0, None)); a.locator_params(nbins=4)
    ax[0].set_ylabel("na figura"); salva(fig, "viz_shepard")


def fig_equidistantes():
    X, r = digitos(500); D = dist(X); c = 200 * np.max(D)**2; E = np.sqrt((D**2 + c * (1 - np.eye(len(D)))) / c); i = np.triu_indices(len(D), 1); print("distâncias", (D[i].min(), D[i].max()), (E[i].min(), E[i].max())); Y0 = componentes(X, 2)[0]
    fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.6), layout="constrained", width_ratios=(1, 1.5, 1, 1.5)); S = []
    for k, (A, t) in enumerate(((D, "dígitos"), (E, "quase equidistantes"))):
        Y, f = tsne(A, 30, Y0); S.append(Y); v = componentes(X if k == 0 else np.c_[X, np.sqrt(c / 2) * np.eye(len(X))], 2)[2]; print(t, "KL", f, "fração das duas componentes", v[:2].sum() / v.sum()); a = ax[2 * k]; a.hist(A[i] / A[i].mean(), np.linspace(0, 2, 81), color=".6"); a.set(yticks=[], xticks=[0, 1, 2]); a.spines["left"].set_visible(False); a.set_title("distâncias / média", fontsize=7.5); a = ax[2 * k + 1]
        for q in range(10): a.plot(*Y[r == str(q)].T, "o", ms=1.8, color=plt.cm.tab10(q), mew=0)
        limpa(a); a.set_title(t, fontsize=8); a.set_aspect("equal")
    print("diferença entre os mapas / tamanho", np.linalg.norm(S[0] - S[1]) / np.linalg.norm(S[0])); salva(fig, "viz_equidistantes")


def fig_engana():
    g = np.random.default_rng(2); fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.45), layout="constrained")
    X = np.r_[g.normal(0, 1, (150, 2)), g.normal(0, .1, (150, 2)) + [6, 0]]; D = dist(X); Y = tsne(D, 30, X)[0]; e = lambda Y: [np.sqrt(((Y[s] - Y[s].mean(0))**2).sum(1).mean()) for s in (slice(150), slice(150, 300))]; print("raios nos dados", np.round(e(X), 2), "no mapa", np.round(e(Y), 2))
    Z = g.standard_normal((400, 50)); E = dist(Z); Z0 = componentes(Z, 2)[0]; W = [tsne(E, p, Z0)[0] for p in (3, 40)]
    for a, U, t, k in zip(ax, (X, Y, *W), ("dois grupos", "t-SNE dos dois", "ruído, perplex. 3", "ruído, perplex. 40"), (150, 150, 400, 400)): a.plot(*U[:k].T, "o", ms=1.7, color=cores[0], mew=0); a.plot(*U[k:].T, "o", ms=1.7, color=cores[1], mew=0); limpa(a); a.set_title(t, fontsize=8); a.set_aspect("equal", "datalim")
    salva(fig, "viz_engana")


def tab_polos():
    X, r = digitos(1797); D = dist(X); np.fill_diagonal(D, np.inf); c = np.bincount(D.argmin(1), minlength=len(D)); print("dígitos: maior número de itens com o mesmo vizinho mais próximo", c.max(), "itens que ninguém tem", (c == 0).mean().round(3)); g = np.random.default_rng(0)
    for p in (2, 5, 10, 50, 500): D = dist(g.standard_normal((1000, p))); np.fill_diagonal(D, np.inf); c = np.bincount(D.argmin(1), minlength=1000); print(p, "máx", c.max(), "acima de 5:", np.maximum(c - 5, 0).sum())


def tab_minimos():
    X, r = digitos(200); D = dist(X); g = np.random.default_rng(0); h = [smacof(D, componentes(X, 2)[0], 1000, 1e-7)[1]]; print("das componentes", h[0][[0, 1, 10, -1]].round(0), len(h[0])); f = [smacof(D, g.standard_normal((200, 2)) * 10, 1000, 1e-7)[1][-1] for _ in range(20)]; print("de 20 sorteios: mín, mediana, máx", np.quantile(f, [0, .5, 1]).round(0), "distintos", len(set(np.round(f, -1))))


if __name__ == "__main__":
    F = [fig_rolo, fig_mapas, fig_equidistantes, fig_engana, tab_polos, tab_minimos]
    principal({f.__name__: f for f in F}, F)
