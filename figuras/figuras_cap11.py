"""Gera as figuras e os números das tabelas do capítulo 11."""
from figuras_base import *
from math import erf
import zlib
from comprime import comprime, expande
from figuras_cap7 import catarina
from marching_cubes import marching_cubes
from medidas_malha import medidas_malha
from niveis import niveis, reduz
from ordem import ordem_observada

Phi = np.vectorize(lambda x: .5 * (1 + erf(x / 2**.5)))


def corte():
    d = np.load(codigos / "dados/joelho.npz"); return d["f"].astype(float), d["h"]


def fig_niveis():
    """Um corte do joelho reduzido antes e depois da função de transferência."""
    f, _ = corte(); g = f[:, 82, :][:152, :176]; T = lambda x: np.exp(-((x - 250) / 60)**2); N = niveis(g); M = niveis(T(g)); k = 3
    fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.5), layout="constrained")
    for a, I, t, v in zip(ax, (g, T(g), T(N[k]), M[k]), ("dado", "$T(f)$", "$T$ da média", "média de $T$"), ((-300, 900), (0, 1), (0, .5), (0, .5))): a.imshow(I[:, ::-1].T, cmap="gray", vmin=v[0], vmax=v[1]); limpa(a, t)
    s = [reduz(q) for q in N[:-1]]; print("média de T por nível (T da média, média de T):", [(T(a).mean().round(4), b.mean().round(4)) for a, b in zip(N[:5], M[:5])]); print("faixa por nível", [(q.min().round(), q.max().round()) for q in N[:5]]); print("fração acima de 300", [(q > 300).mean().round(4) for q in N[:5]])
    salva(fig, "con_niveis")


def tab_comprime():
    f, h = corte(); bruto = f.astype("<i2").tobytes(); print("bruto", len(bruto), "zlib", len(zlib.compress(bruto)), "razão", len(bruto) / len(zlib.compress(bruto)))
    for e in (.5, 5, 20, 50, 100):
        b = comprime(f, e); g = expande(b, f.shape, e); d = abs(g - f).max(); gr = max(abs(np.gradient(g - f, axis=k)).max() for k in range(3)); I = (f > 300) != (g > 300); print(e, "erro", d, "bits/valor", round(8 * len(b) / f.size, 2), "razão", round(len(bruto) / len(b), 1), "erro máximo do gradiente (por célula)", gr, "trocas de lado em 300: %.3f%%" % (100 * I.mean()))


def fig_comprime():
    """Sombreado de um campo suave antes e depois da compressão."""
    n = 240; e = np.linspace(-1, 1, n); x, y = np.meshgrid(e, e, indexing="ij"); f = np.exp(-(x**2 + 2 * y**2)) + .3 * np.sin(4 * x + 2 * y); r = .01 * np.ptp(f); g = expande(comprime(f, r), f.shape, r)
    def luz(f): a, b = np.gradient(f, e, e); N = np.stack([-a, -b, np.ones_like(a)], -1); N /= np.linalg.norm(N, axis=-1, keepdims=True); return np.clip(N @ np.array([-.5, .5, .7]), 0, 1)
    print("eps", r, "erro", abs(f - g).max(), "bits", 8 * len(comprime(f, r)) / f.size); fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.45), layout="constrained")
    for a, I, t in zip(ax, (f, g, luz(f), luz(g)), ("$f$", "$\\tilde f$", "luz em $f$", "luz em $\\tilde f$")): a.imshow(I.T, cmap="gray", origin="lower"); limpa(a, t)
    salva(fig, "con_comprime")


def esfera(n, meio=False):
    e = np.linspace(-1, 1, n + 1); X = np.stack(np.meshgrid(e, e, e, indexing="ij"), -1); c = np.array([.013, .021, -.017]); f = .7 - np.linalg.norm(X - c, axis=-1)
    P, T = marching_cubes(np.where(f > 0, 1., -1.) if meio else f, 0.); P = P * 2 / n; return medidas_malha(P, T)


def fig_ordem():
    N = np.array([10, 20, 40, 80]); A0, V0 = 4 * np.pi * .7**2, 4 / 3 * np.pi * .7**3; fig, ax = plt.subplots(1, 2, figsize=(LARG, 1.9), layout="constrained")
    for m, nome, c in ((False, "interpolação linear", cores[0]), (True, "ponto médio", cores[1])):
        M = [esfera(n, m) for n in N]; A = np.array([q[2] for q in M]); V = np.array([abs(q[3]) for q in M]); print(nome, "áreas", A.round(5), "volumes", V.round(5)); p, x, e = ordem_observada(A); print("  área: ordem", p.round(2), "extrapolada", x.round(5), "erro est.", e, "exata", A0, "erros", abs(A - A0)); p, x, e = ordem_observada(V); print("  volume: ordem", p.round(2), "extrapolado", x.round(5), "exato", V0, "erros", abs(V - V0))
        for a, q, z in zip(ax, (A, V), (A0, V0)): a.loglog(N, abs(q - z) / z, "o-", ms=3, lw=1, color=c, label=nome)
    for a, t in zip(ax, ("área", "volume")): a.set_title(t); a.set_xlabel("células por lado"); a.loglog(N, .6 / N**2, ":", color="0.5", lw=.9); a.minorticks_off(); a.set_xticks(N, N)
    ax[0].set_ylabel("erro relativo"); ax[0].legend(fontsize=7, loc="lower left"); salva(fig, "con_ordem")


def conjunto(m=40, n=70, s=.12, semente=1):
    from scipy.ndimage import gaussian_filter
    e = np.linspace(-1, 1, n); x, y = np.meshgrid(e, e, indexing="ij"); f = 1.1 * np.exp(-((x + .35)**2 + (y + .1)**2) / .12) + .75 * np.exp(-((x - .4)**2 + (y - .15)**2) / .2); g = np.random.default_rng(semente); R = np.stack([gaussian_filter(g.standard_normal((n, n)), 8, mode="wrap") for _ in range(m)]); return e, f, f + s * R / R.std()


def fig_incerteza():
    e, f, F = conjunto(); c = .5; fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained")
    for g in F[:20]: ax[0].contour(e, e, g.T, [c], colors=[cores[0]], linewidths=.4)
    p = (F >= c).mean(0); ax[1].contourf(e, e, p.T, [.025, .25, .5, .75, .975, 1.01], cmap="Blues", vmin=-.1, vmax=1.1); ax[1].contour(e, e, p.T, [.5], colors="k", linewidths=.8); ax[2].contour(e, e, F.mean(0).T, [c], colors="k", linewidths=1); s = F.std(0, ddof=1); gx, gy = np.gradient(F.mean(0), e, e); ax[2].contourf(e, e, (abs(F.mean(0) - c) / s).T, [0, 1.96], colors=[cores[1]], alpha=.45)
    for a, t in zip(ax, ("vinte isolinhas", "probabilidade de $f\\geq c$", "isolinha da média")): a.set_aspect("equal"); limpa(a, t)
    salva(fig, "con_incerteza")
    # cobertura: a faixa pontual de 95% contém a isolinha inteira?
    e, f, F = conjunto(2000, 70, .12, 5); Z = abs(F - f) / .12; faixa = lambda k: np.mean([(abs(f - c)[(np.diff(np.sign(np.pad(g, ((0, 1), (0, 0)), mode="edge") - c), axis=0) != 0)] <= k * .12).all() for g in F]); print("isolinha inteira na faixa pontual", faixa(1.96), "pontual", (Z <= 1.96).mean()); q = np.quantile(Z.max((1, 2)), .95); print("quantil do máximo", q, "cobre", faixa(q))


def tab_amostra():
    g = np.random.default_rng(0)
    for eps in (.05, .02, .01, .005): n = np.log(2 * 2500 / .05) / 2 / eps**2; print(eps, "um pixel", np.ceil(np.log(2 / .05) / 2 / eps**2), "2500 células", np.ceil(n))
    N = 2_000_000; X = np.clip(.5 + .15 * g.standard_normal((N, 2)), 0, .9999); i = lambda X: np.bincount((X * 50).astype(int) @ [50, 1], minlength=2500) / len(X); H = i(X)
    for n in (1000, 10000, 57565): print(n, "maior erro de uma célula", abs(i(X[g.choice(N, n, replace=False)]) - H).max())


if __name__ == "__main__":
    principal(globals(), [fig_niveis, tab_comprime, fig_comprime, fig_ordem, fig_incerteza, tab_amostra])
