"""Gera as figuras e os números das tabelas do capítulo 2."""
from figuras_base import *
from cubica import cubica
from krigagem import krigagem
from multilinear import multilinear
from scipy.spatial import Delaunay


def fig_grades():
    g = np.random.default_rng(3)
    fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.35), layout="constrained")
    def linhas(a, X, Y):
        a.plot(X, Y, color="0.45", lw=.7); a.plot(X.T, Y.T, color="0.45", lw=.7)
        a.plot(X, Y, "o", color=cores[0], ms=2)
    u = np.linspace(0, 1, 7)
    linhas(ax[0], *np.meshgrid(u, u))
    linhas(ax[1], *np.meshgrid(u, u**2))
    r, t = np.meshgrid(.35 + .65 * u, u * np.pi / 2); linhas(ax[2], r * np.cos(t), r * np.sin(t))
    b = np.linspace(0, 1, 6)
    P = np.vstack([[(s, 0), (s, 1), (0, s), (1, s)] for s in b]); P = np.unique(P, axis=0)
    Q = np.array([p for p in np.stack(np.meshgrid(b[1:-1], b[1:-1]), -1).reshape(-1, 2)]) + g.uniform(-.06, .06, (16, 2))
    P = np.vstack([P, Q]); ax[3].triplot(*P.T, Delaunay(P).simplices, color="0.45", lw=.7); ax[3].plot(*P.T, "o", color=cores[0], ms=2)
    for a, t in zip(ax, ("uniforme", "retilínea", "curvilínea", "não estruturada")):
        limpa(a, t); a.set_aspect("equal")
    salva(fig, "dad_grades")


def fig_alias():
    x = np.linspace(0, 1, 1000)
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.4), layout="constrained", sharey=True)
    for a, n in zip(ax, (10, 24, 90)):
        s = np.arange(n + 1) / n
        a.plot(x, np.cos(18 * np.pi * x), color="0.7", lw=.9)
        a.plot(s, np.cos(18 * np.pi * s), "-o", color=cores[1], lw=1, ms=2 if n < 50 else 0)
        a.set_title(f"{n} intervalos"); a.set_xticks([0, 1]); a.set_yticks([-1, 0, 1])
    salva(fig, "dad_alias")


def ml(p, fm=6, al=.25):
    x, y, z = np.moveaxis(np.asarray(p), -1, 0)
    r = np.sqrt(x**2 + y**2)
    return (1 - np.sin(np.pi * z / 2) + al * (1 + np.cos(2 * np.pi * fm * np.cos(np.pi * r / 2)))) / (2 * (1 + al))


def reconstroi(F, n, lado, q):
    """Vizinho, linear e cúbica em q, de n intervalos por eixo em [-lado, lado], com uma camada a mais."""
    h = 2 * lado / n
    e = -lado + h * np.arange(-1, n + 2)
    f = F(np.stack(np.meshgrid(e, e, e, indexing="ij"), -1))
    x = (q + lado) / h + 1
    return f[tuple(np.rint(x).astype(int).T)], multilinear(f, x), cubica(f, x)


def suave(p):
    x, y, z = np.moveaxis(np.asarray(p), -1, 0)
    return np.exp(-(x**2 + 2 * y**2 + z**2)) + .3 * np.sin(2 * x + y) * z


def tab_ordem():
    q = np.random.default_rng(0).uniform(-1, 1, (20000, 3))
    ant = None
    for n in (10, 20, 40, 80):
        e = np.array([abs(r - suave(q)).max() for r in reconstroi(suave, n, 1, q)])
        print(n, " ".join(f"{v:.2e}" for v in e), "" if ant is None else np.round(ant / e, 2)); ant = e
    e = [np.sqrt(((r - ml(q))**2).mean()) for r in reconstroi(ml, 39, 1, q)]
    print("Marschner-Lobb 40^3, eqm", np.round(e, 4), "desvio do sinal", ml(q).std().round(3))


def fig_interp():
    s = np.linspace(-1, 1, 360)
    q = np.stack([*np.meshgrid(s, s, indexing="ij"), np.zeros((360, 360))], -1).reshape(-1, 3)
    imgs = [ml(q), *reconstroi(ml, 39, 1, q)]
    fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.45), layout="constrained")
    for a, im, t in zip(ax, imgs, ("exato", "mais próximo", "trilinear", "cúbica")):
        a.imshow(im.reshape(360, 360).T, origin="lower", cmap="gray", vmin=imgs[0].min(), vmax=imgs[0].max()); limpa(a, t)
        print(t, "eqm no corte", np.sqrt(((im - imgs[0])**2).mean()).round(4))
    salva(fig, "dad_interp")


def fig_derivada():
    """Erro da diferença centrada de sen x com ruído."""
    g = np.random.default_rng(0)
    h = np.geomspace(3e-3, 1, 30)
    x = g.uniform(0, 2 * np.pi, 20000)
    fig, a = plt.subplots(figsize=(3.1, 1.9), layout="constrained")
    for cor, s in zip(cores, (1e-4, 1e-3, 1e-2)):
        e = [np.sqrt((((np.sin(x + d) - np.sin(x - d) + s * (g.normal(size=x.size) - g.normal(size=x.size))) / (2 * d) - np.cos(x))**2).mean()) for d in h]
        teo = np.sqrt((h**2 / 6)**2 / 2 + s**2 / (2 * h**2)); hot = (3 * s)**(1 / 3)
        a.loglog(h, teo, color=cor, lw=1); a.loglog(h, e, "o", color=cor, ms=2.5)
        k = int(np.argmin(e)); a.text(h[0] * 1.05, teo[0] * 1.25, f"$\\sigma=10^{{{int(np.log10(s))}}}$", color=cor, fontsize=8)
        print(f"sigma {s:g}: h ótimo pela cota {hot:.3f}, medido {h[k]:.3f}, erro mínimo {e[k]:.2e}, cota no ótimo {np.sqrt(3) * hot**2 / 6:.2e}")
    a.set(xlabel="$h$", ylabel="erro da derivada", ylim=(4e-4, 9))
    salva(fig, "dad_derivada")


def luas(n, g):
    t = g.uniform(0, np.pi, n); y = g.integers(0, 2, n)
    X = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), .5 - np.sin(t)])
    return X + g.normal(0, .28, (n, 2)), y


def perda_validacao(u, dados):
    """Erro quadrático de validação da regressão por núcleo. u = (log10 da largura, log10 da regularização)."""
    X, y, V, w = dados
    K = lambda a, b: np.exp(-((a[:, None] - b)**2).sum(-1) / (2 * 10**(2 * u[0])))
    c = np.linalg.solve(K(X, X) + 10**u[1] * np.eye(len(X)), y - .5)
    return ((K(V, X) @ c + .5 - w)**2).mean()


def fig_resposta():
    g = np.random.default_rng(1)
    dados = (*luas(80, g), *luas(400, g))
    lo, hi = np.array([-1.2, -4]), np.array([1, 1])
    n = 45
    G = np.stack(np.meshgrid(*[np.linspace(a, b, n) for a, b in zip(lo, hi)], indexing="ij"), -1).reshape(-1, 2)
    F = np.log10([perda_validacao(u, dados) for u in G])
    # 24 pontos de um reticulado de Kronecker
    X = lo + (hi - lo) * ((.5 + np.arange(1, 25)[:, None] * np.array([.7548776662, .5698402910])) % 1)
    f = np.log10([perda_validacao(u, dados) for u in X])
    larg = np.array([.45, 1.2])
    P, S = krigagem(X, f, G, larg)
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained")
    ext = (lo[0], hi[0], lo[1], hi[1]); v = dict(vmin=F.min(), vmax=np.quantile(F, .97))
    for a, z, t, k in zip(ax, (F, P, S), ("2025 avaliações", "24 avaliações", "desvio padrão"), (dict(cmap="viridis", **v), dict(cmap="viridis", **v), dict(cmap="Blues"))):
        a.imshow(z.reshape(n, n).T, origin="lower", extent=ext, aspect="auto", interpolation="bilinear", **k)
        a.set_title(t); a.set_xlabel("$\\log_{10}$ largura"); a.set_xticks([-1, 0, 1])
        if a is not ax[0]:
            a.plot(*X.T, "o", ms=2.2, color="w" if a is ax[1] else cores[1]); a.set_yticks([])
    ax[0].set_ylabel("$\\log_{10}\\lambda$")
    i, j = F.argmin(), P.argmin()
    ax[0].plot(*G[i], "x", color="w"); ax[1].plot(*G[j], "x", color="w")
    salva(fig, "dad_resposta")
    e = abs(P - F)
    print("mínimo real", G[i], 10**F[i], "previsto em", G[j], "perda real ali", 10**F[j], "melhor das 24", 10**f.min())
    print("erro mediano/máx (log10)", np.median(e), e.max(), "desvio previsto mediano/máx", np.median(S), S.max(),
          "correlação de postos", np.corrcoef(e.argsort().argsort(), S.argsort().argsort())[0, 1].round(2), "amplitude", np.ptp(F))
    for a, b in ((0, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 1)):
        m = (S >= np.quantile(S, a)) & (S <= np.quantile(S, b)); print(f"terço {a:.2f}: desvio médio {S[m].mean():.3f}, erro eqm {np.sqrt((e[m]**2).mean()):.3f}")


if __name__ == "__main__":
    principal(globals(), [fig_grades, fig_alias, tab_ordem, fig_interp, fig_derivada, fig_resposta])
