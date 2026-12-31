"""Gera as figuras e os números das tabelas do capítulo 10."""
from figuras_base import *
from scipy.ndimage import label
from arvore import arvore_contorno
from grupos import grupos
from malha import tipo, vizinhos
from persistencia import persistencia


def monte(n=81):
    """Soma de gaussianas com três máximos e uma depressão."""
    e = np.linspace(-1, 1, n); x, y = np.meshgrid(e, e, indexing="ij"); f = np.zeros((n, n))
    for a, u, v, s in ((1., -.45, -.35, .3), (.8, .5, -.3, .27), (.9, .05, .5, .28), (-.3, .1, -.02, .2)): f += a * np.exp(-((x - u)**2 + (y - v)**2) / 2 / s**2)
    f[[0, -1]] = f[:, [0, -1]] = -.02; return e, f


def diagrama(ax, f, P, tau=None, **k):
    f = np.asarray(f); a, b = f.min(), f.max(); ax.plot([a, b], [a, b], color="0.6", lw=.7); q = np.array([(f[s], f[m]) for m, s in P] + [(a, b)]); ax.plot(*q.T, "o", ms=2.8, mec="none", **k)
    if tau: ax.plot([a, b - tau], [a + tau, b], color="0.3", lw=.7, ls="--")
    ax.set_xlabel("morte", labelpad=1); ax.set_ylabel("nascimento", labelpad=1); ax.set_aspect("equal"); ax.spines[["top", "right"]].set_visible(False)


CORTES = (.95, .6, .385, .3, .05)


def fig_passa():
    e, f = monte(); n = len(e); P = persistencia(f.ravel(), vizinhos(n, n)); g = f.ravel(); print("pares", sorted([(round(g[m], 3), round(g[s], 3)) for m, s in P], reverse=True)[:6]); t = tipo(f, n, n); print("tipos", {k: int((t == k).sum()) for k in np.unique(t)})
    fig, ax = plt.subplots(1, 5, figsize=(LARG, 1.25), layout="constrained")
    for a, c in zip(ax, CORTES):
        A = f >= c; r = label(A)[1]; b = label(np.pad(~A, 1, constant_values=True), np.ones((3, 3)))[1] - 1; a.contour(e, e, f.T, 12, colors="0.75", linewidths=.4); a.contourf(e, e, f.T, [c, 9], colors=[cores[0]], alpha=.6); limpa(a, f"$c={str(c).replace('.', '{,}')}$"); a.set_aspect("equal"); a.set_xlabel(f"$\\chi={r}-{b}={r - b}$", fontsize=8, labelpad=2); print(c, r, b)
    salva(fig, "top_passa")


def sinal(n=400):
    x = np.linspace(0, 1, n); return x, .55 * np.exp(-((x - .2) / .07)**2) + 1. * np.exp(-((x - .5) / .1)**2) + .75 * np.exp(-((x - .8) / .06)**2) + .25 * np.exp(-((x - .67) / .05)**2) + .1 * x


def fig_barras():
    x, f = sinal(); n = len(x); V = [[j for j in (i - 1, i + 1) if 0 <= j < n] for i in range(n)]; g = f + np.random.default_rng(2).uniform(-.06, .06, n)
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained", width_ratios=(1.35, 1.35, 1))
    for a, h, t in zip(ax, (f, g), ("$f$", "$g$, com $|f-g|\\leq0{,}06$")):
        P = persistencia(h, V); a.plot(x, h, color="0.3", lw=.7); a.spines[["top", "right"]].set_visible(False); a.set_title(t, fontsize=8, pad=2); a.set_xticks([]); a.set_ylim(-.08, 1.2)
        for m, s in P + [(int(h.argmax()), int(h.argmin()))]:
            if h[m] - h[s] > .12: a.plot([x[m]] * 2, [h[s], h[m]], color=cores[1], lw=1.6)
        print(t, len(P) + 1, "máximos; persistências", np.sort([h[m] - h[s] for m, s in P])[::-1][:5].round(3))
    diagrama(ax[2], g, persistencia(g, V), color="0.55"); q = persistencia(f, V); ax[2].plot([f[s] for _, s in q] + [f.min()], [f[m] for m, _ in q] + [f.max()], "o", ms=4.5, mfc="none", mec=cores[1]); salva(fig, "top_barras")


def fig_contorno():
    e, f = monte(41); n = len(e); g = f.ravel(); A = np.array([v for v in np.ndindex(n, n)]); V = vizinhos(n, n); ar = np.array([(i, j) for i in range(n * n) for j in V[i] if i < j]); T = arvore_contorno(g, ar)
    # o bordo cria arcos curtos: descarta folhas com altura menor que 0,02
    while True:
        gr = {}
        for a, b in T: gr[a] = gr.get(a, 0) + 1; gr[b] = gr.get(b, 0) + 1
        c = [(g[a] - g[b], a, b) for a, b in T if (gr[a] == 1 or gr[b] == 1) and g[a] - g[b] < .02]
        if not c: break
        _, a, b = min(c); T.remove((a, b)); s = b if gr[a] == 1 else a; alto = [q for q in T if q[1] == s]; baixo = [q for q in T if q[0] == s]
        if len(alto) == 1 and len(baixo) == 1: T.remove(alto[0]); T.remove(baixo[0]); T.append((alto[0][0], baixo[0][1]))
    print("arcos", [(A[a].tolist(), A[b].tolist(), round(g[a], 3), round(g[b], 3)) for a, b in T]); fig, ax = plt.subplots(1, 2, figsize=(LARG, 2.), layout="constrained"); ax[0].contour(e, e, f.T, 22, colors="0.6", linewidths=.5)
    N = sorted({v for q in T for v in q}); 
    for a, b in T:
        for u, z in ((ax[0], None), (ax[1], g)):
            p = e[A[[a, b]]]; u.plot(p[:, 0], p[:, 1] if z is None else z[[a, b]], color=cores[0], lw=1.2)
    for v in N:
        k = "o" if sum(v in q for q in T) == 1 else "s"; ax[0].plot(*e[A[v]], k, ms=4, color=cores[1] if k == "o" else "w", mec="k", mew=.7); ax[1].plot(e[A[v][0]], g[v], k, ms=4, color=cores[1] if k == "o" else "w", mec="k", mew=.7)
    ax[0].set_aspect("equal"); limpa(ax[0], "isolinhas"); ax[1].set_xticks([]); ax[1].set_ylabel("valor de $f$", labelpad=1); ax[1].set_title("árvore de contorno", fontsize=8, pad=2); ax[1].spines[["top", "right", "bottom"]].set_visible(False); salva(fig, "top_contorno")


def fig_grupos():
    from figuras_cap8 import C, S, W
    g = np.random.default_rng(3); X = np.concatenate([c + S * .85 * g.standard_normal((int(130 * w), 2)) for w, c in zip(W, C)]); n = 90; e = np.linspace(-2.8, 2.8, n); G = np.stack(np.meshgrid(e, e, indexing="ij"), -1); V = vizinhos(n, n); fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.8), layout="constrained")
    for h in (.12, .18, .25, .35, .5):
        f = np.exp(-((G[:, :, None] - X)**2).sum(-1) / 2 / h**2).mean(-1).ravel(); f /= f.max(); P = persistencia(f, V); p = np.sort([f[m] - f[s] for m, s in P] + [1. - f.min()])[::-1]; print("h", h, "máximos", len(p), "persistências", p[:6].round(3))
        if h == .18:
            tau = (p[2] + p[3]) / 2; I = np.array(grupos(f, V, tau)); print("limiar", tau, "grupos", len(set(I))); m = [a for a, _ in P] + [int(f.argmax())]; q = G.reshape(-1, 2); j = np.rint((X + 2.8) / 5.6 * (n - 1)).astype(int); r = I[j[:, 0] * n + j[:, 1]]
            ax[0].contour(e, e, f.reshape(n, n).T, 10, colors="0.6", linewidths=.5); ax[0].plot(*q[m].T, ".", ms=3, color=cores[1]); diagrama(ax[1], f, P, tau, color=cores[1])
            for k, u in enumerate(sorted(set(r), key=lambda u: -f[u])): ax[2].plot(*X[r == u].T, ".", ms=1.8, color=cores[k])
            d = np.concatenate([np.full(int(130 * w), k) for k, w in enumerate(W)]); print("acordo com a origem", sum(max((d[r == u] == k).sum() for k in range(3)) for u in set(r)) / len(X))
    for a, t in ((ax[0], "densidade, $h=0{,}18$"), (ax[2], "três grupos")): a.set(xlim=(-2.8, 2.8), ylim=(-2.8, 2.8), aspect="equal"); limpa(a, t)
    salva(fig, "top_grupos")


def tab_ruido():
    """Máximos do monte com ruído uniforme em [-a, a], antes e depois do limiar 2a."""
    e, f = monte(); n = len(e); V = vizinhos(n, n)
    for a in (0, .01, .02, .05, .1, .2):
        r = []
        for k in range(10):
            g = (f + np.random.default_rng(k).uniform(-a, a, f.shape)).ravel(); p = np.array([g[m] - g[s] for m, s in persistencia(g, V)] + [g.max() - g.min()]); r.append((len(p), (p > max(2 * a, 1e-9)).sum(), np.sort(p)[::-1][3]if len(p)>3 else 0.))
        print(a, np.mean(r, 0).round(3), "acima de 2a, min e max", min(q[1] for q in r), max(q[1] for q in r), "maior falso", round(max(q[2] for q in r), 3))


if __name__ == "__main__":
    principal(globals(), [fig_passa, fig_barras, fig_contorno, fig_grupos, tab_ruido])
