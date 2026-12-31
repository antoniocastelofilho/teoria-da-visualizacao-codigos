"""Gera as figuras e os números das tabelas do capítulo 21."""
from figuras_base import *
from espectrograma import espectrograma
from figuras_cap17 import dados, le
from fluxo import fluxo
from poucos import poucos
from tfidf import tfidf
from vetores_palavras import vetores_palavras


def machado():
    M = np.load(dados / "machado.npz"); return M["palavras"], M["texto"].astype(int), M["inicio"], M["titulos"], M["anos"]


def pedacos(tamanhos, g):
    """Corta cada romance em pedaços de tamanho sorteado. Devolve contagens, romance e tamanho."""
    P, T, I, _, _ = machado(); C, r = [], []
    for k in range(len(I) - 1):
        i = I[k]
        while i + (t := int(g.choice(tamanhos))) <= I[k + 1]: C.append(np.bincount(T[i:i + t], minlength=len(P))); r.append(k); i += t
    C = np.array(C, float); return C, np.array(r), C.sum(1)


def vizinho(X):
    D = (X**2).sum(1)[:, None] + (X**2).sum(1) - 2 * X @ X.T; np.fill_diagonal(D, np.inf); return D.argmin(1)


def fig_textos():
    P, T, I, tit, ano = machado(); g = np.random.default_rng(0); C, r, n = pedacos([300, 3000], g); p = np.bincount(T) / len(T); print("palavras", len(T), "vocabulário", len(P), "pedaços", len(C), "curtos", (n == 300).sum(), "|p|^2", (p**2).sum(), "das mais comuns", P[np.argsort(-p)[:8]])
    X = tfidf(C); so = np.array([(C[r == k] > 0).any(0) for k in range(10)]).sum(0) > 1; Y = tfidf(C[:, so]); print("palavras em mais de um romance", so.sum())
    for nome, Z in (("contagens", C), ("frequências", C / n[:, None]), ("contagens, cosseno", C / np.linalg.norm(C, axis=1)[:, None]), ("tf-idf, cosseno", X), ("tf-idf sem palavras de um só romance", Y)): v = vizinho(Z); print(f"{nome}: vizinho do mesmo romance {(r[v] == r).mean():.3f}, do mesmo tamanho {(n[v] == n).mean():.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained")
    for a, Z, t, c in ((ax[0], C, "contagens", [cores[int(m == 3000)] for m in n]), (ax[1], X, "tf-idf, norma $1$", [cores[int(ano[k] > 1879)] for k in r])):
        U, s, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False); print(t, "fração da variância", (s[:2]**2).sum() / (s**2).sum(), "corr. eixo 1 e tamanho", np.corrcoef(U[:, 0], n)[0, 1]); a.scatter(*(U[:, :2] * s[:2]).T, c=c, s=4, lw=0); a.set_title(t); a.set_xticks([]); a.set_yticks([])
    F = np.bincount(T); b = ax[2]
    for k in range(10):
        w = T[I[k]:I[k + 1]]; c = np.bincount(w); c = c[c > 0]; m = np.unique(np.geomspace(100, len(w), 40).astype(int)); q = m / len(w); b.plot(m / 1000, np.array([(1 - (1 - x)**c).sum() for x in q]) / 1000, lw=.8, color=cores[int(ano[k] > 1879)]); print(tit[k], len(w), len(c), "em 20 mil:", round((1 - (1 - 20000 / len(w))**c).sum()))
    b.set_title("vocabulário (mil)"); b.set_xlabel("palavras lidas (mil)"); salva(fig, "txt_textos")


def tab_palavras():
    P, T, *_ = machado(); F = np.bincount(T); voc = np.argsort(-F, kind="stable")[:6000]; pos = -np.ones(len(P), int); pos[voc] = np.arange(6000); U, s, V = vetores_palavras(pos[T], 6000)
    N = {}
    for a in (0, .5, 1):
        W = U * s**a; W /= np.linalg.norm(W, axis=1)[:, None]
        for w in ("dinheiro", "deputado", "capitu", "casamento", "chapéu"): N[w, a] = [str(P[voc[j]]) for j in np.argsort(-W @ W[pos[np.searchsorted(P, w)]])[1:6]]
        K = np.argsort(-W[:1000] @ W.T, 1)[:, 1:11]; N[a] = K
    for k, v in N.items():
        if isinstance(k, tuple): print(k, v)
    print("vizinhos em comum, de 10, nas 1000 mais comuns: 0 e 1:", np.mean([len(set(a) & set(b)) for a, b in zip(N[0], N[1])]), "0 e 1/2:", np.mean([len(set(a) & set(b)) for a, b in zip(N[0], N[.5])]))


def fig_atencao():
    g = np.random.default_rng(3); n, d = 14, 4; V = g.standard_normal((n, d)); K = g.standard_normal((n, d)); Q = K + .5 * g.standard_normal((n, d)); A = np.exp(Q @ K.T / 2); A /= A.sum(1, keepdims=True)
    B = np.array([poucos(a, V, a) for a in A]); print("mesma saída", abs(A @ V - B @ V).max(), "pesos positivos", (B > 1e-9).sum(1), "maior peso no mesmo item", (A.argmax(1) == B.argmax(1)).sum(), "peso médio que mudou de lugar", abs(A - B).sum(1).mean() / 2)
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained", width_ratios=[1, 1, .42])
    for a, M, t, c in ((ax[0], A, "pesos $A$", "Blues"), (ax[1], B, "outros pesos, $A'$", "Blues"), (ax[2], A @ V, "saída", "RdBu")): h = abs(M).max(); im = a.imshow(M, cmap=c, vmin=0 if c == "Blues" else -h, vmax=max(A.max(), B.max()) if c == "Blues" else h, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title(t)
    ax[0].set_ylabel("item que lê"); ax[0].set_xlabel("item lido"); ax[1].set_xlabel("item lido"); salva(fig, "txt_atencao")


def fig_fluxo():
    P, T, I, _, _ = machado(); w = P[T[I[7]:I[8]]]; nomes = ["capitu", "escobar", "ezequiel", "sancha", "justina"]; m = 60; x = (np.arange(len(w)) + .5) / len(w); u = (np.arange(m) + .5) / m; F = np.array([np.exp(-(u[:, None] - x[w == q])**2 / 2 / .02**2).sum(1) for q in nomes]); print({q: int((w == q).sum()) for q in nomes})
    fig, ax = plt.subplots(3, 1, figsize=(LARG, 3.1), layout="constrained", sharex=True); tons = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#999999"]
    for a, k, t in zip(ax, ("zero", "simetrico", "calmo"), ("base zero", "base simétrica", "base de menor inclinação")):
        G = fluxo(F, k); print(t, "soma das inclinações ao quadrado", (np.diff(G)**2).sum())
        for i, q in enumerate(nomes): a.fill_between(u, G[i], G[i + 1], color=tons[i], lw=.4, ec="w", label=q.capitalize())
        a.set_title(t); a.set_yticks([]); a.spines[:].set_visible(False); a.set_xlim(0, 1)
    ax[2].set_xticks([0, .5, 1], ["início", "meio", "fim"]); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=5); salva(fig, "txt_fluxo")


def som(R=8000):
    t = np.arange(R) / R; x = np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 466.16 * t)
    for c in (.5, .52): x[int(c * R)] += 25
    return x


def fig_som():
    R = 8000; x = som(R); fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained", sharey=True)
    for a, m in zip(ax, (64, 256, 1024)): S = espectrograma(x, m, 8); f = np.fft.rfftfreq(m, 1 / R); k = f < 1000; a.imshow(np.log10(S[k] + 1e-3), origin="lower", aspect="auto", cmap="Greys", vmin=-1, vmax=np.log10(S[k].max()), extent=[m / 2 / R, 1 - m / 2 / R, -R / m / 2, f[k][-1] + R / m / 2], interpolation="nearest"); a.set_title(f"janela de {round(1000 * m / R)} ms"); a.set_xlim(.35, .65); a.set_ylim(250, 700); a.set_xlabel("tempo (s)")
    ax[0].set_ylabel("frequência (Hz)"); salva(fig, "txt_som")


def tab_digitos():
    X, r, _ = le("digitos.csv"); D = np.linalg.norm(X[:, None] - X, axis=-1); np.fill_diagonal(D, np.inf); G = X.reshape(-1, 8, 8); S = np.zeros_like(G); S[:, :, 1:] = G[:, :, :-1]; s = np.linalg.norm(S - G, axis=(1, 2)); o = np.where(r[:, None] != r, D, np.inf).min(1); np.fill_diagonal(D, np.nan)
    print("deslocado", np.median(s), "vizinho mais próximo", np.median(np.nanmin(D, 1)), "mais próximo de outro algarismo", np.median(o), "par qualquer", np.nanmedian(D), "fração em que o deslocado é mais distante que outro algarismo", (s > o).mean())


if __name__ == "__main__":
    F = [fig_textos, tab_palavras, fig_atencao, fig_fluxo, fig_som, tab_digitos]
    principal({f.__name__: f for f in F}, F)
