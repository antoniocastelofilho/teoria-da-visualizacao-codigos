"""Gera as figuras e os números das tabelas do capítulo 8."""
from figuras_base import *
from figuras_cap7 import catarina
from criticos import criticos
from ftle import ftle
from indice import indice
from lic import lic
from multilinear import multilinear
from rk4 import rk4


def textura(ax, v, a, b, m=36, n=200, semente=0, claro=.55):
    a, b = np.array(a, float), np.array(b, float); k = np.array([n, int(n * (b - a)[1] / (b - a)[0])])
    x = a + (np.stack(np.indices(k), -1) + .5) / k * (b - a); V = v(x) / (b - a) * k
    I = lic(V, np.random.default_rng(semente).random(k), m); I = np.clip(.5 + (I - I.mean()) / (4 * I.std()), 0, 1)
    ax.imshow(claro + (1 - claro) * I.T, origin="lower", extent=(a[0], b[0], a[1], b[1]), cmap="gray", vmin=0, vmax=1)


def fig_classes():
    casos = {"nó": [[1, 0], [0, .4]], "sela": [[1, 0], [0, -1]], "foco": [[.25, -1], [1, .25]], "centro": [[0, -1], [1, 0]]}
    fig, ax = plt.subplots(1, 5, figsize=(LARG, 1.15), layout="constrained", width_ratios=(1, 1, 1, 1, 1.25))
    for a, (n, J) in zip(ax, casos.items()):
        J = np.array(J); textura(a, lambda x: x @ J.T, (-1, -1), (1, 1), 30, 120); a.plot(0, 0, "o", ms=3, color=cores[1]); limpa(a, n)
    q = np.linspace(-2, 2, 100); a = ax[4]; a.plot(q, q**2 / 4, color=cores[0], lw=1); a.axhline(0, color="0.3", lw=.7); a.plot([0, 0], [0, 1.2], color=cores[2], lw=1)
    for x, y, s in ((0, -.45, "sela"), (-1.55, .22, "nó"), (1.55, .22, "nó"), (-.75, .75, "foco"), (.75, .75, "foco")): a.text(x, y, s, ha="center", va="center", fontsize=7)
    a.set(ylim=(-.8, 1.2), xticks=[], yticks=[]); a.set_xlabel("traço", labelpad=1); a.set_ylabel("determinante", labelpad=1, fontsize=8); salva(fig, "tov_classes")


# campo gradiente de uma soma de gaussianas (densidade) e o seu esqueleto
C = np.array([[-1.1, -.6], [1., -.8], [.1, 1.]]); W = np.array([1., .9, 1.1]); S = .62


def dens(x): return sum(w * np.exp(-((x - c)**2).sum(-1) / 2 / S**2) for w, c in zip(W, C))
def grad(x): return sum(-w * (x - c) / S**2 * np.exp(-((x - c)**2).sum(-1) / 2 / S**2)[..., None] for w, c in zip(W, C))


def separatrizes(v, P, J, h, n, sinal=(1, -1)):
    """Linhas que saem das selas nas direções próprias. sinal 1: instável; -1: estável."""
    L = []
    for p, j in zip(P, J):
        w, e = np.linalg.eig(j)
        if np.isreal(w).all() and w[0].real * w[1].real < 0:
            for s in sinal:
                d = e[:, (w.real * s).argmax()].real
                for q in (d, -d):
                    u = lambda x, t: s * v(x) / max(np.linalg.norm(v(x)), 1e-9)
                    L.append((s, rk4(u, p + 1e-2 * q, h, n)))
    return L


def fig_bacias():
    g = np.random.default_rng(3); n = 90; e = np.linspace(-2.4, 2.4, n); G = np.stack(np.meshgrid(e, e, indexing="ij"), -1); V = grad(G)
    P, J = criticos(V); P = P / (n - 1) * 4.8 - 2.4; J = J * (n - 1) / 4.8; perto = np.linalg.norm(P, axis=1) < 2; P, J = P[perto], J[perto]
    for p, j in zip(P, J): print("crítico", p.round(2), "autovalores", np.linalg.eigvals(j).round(2))
    X = np.concatenate([c + S * .85 * g.standard_normal((int(130 * w), 2)) for w, c in zip(W, C)])
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.7), layout="constrained")
    ax[0].plot(*X.T, ".", ms=1.6, color="0.35"); textura(ax[1], grad, (-2.4, -2.4), (2.4, 2.4), 30)
    F = rk4(lambda x, t: grad(x) / (.02 + np.linalg.norm(grad(x), axis=-1, keepdims=True)), X, .02, 400)[-1]; r = np.linalg.norm(F[:, None] - C, axis=-1).argmin(1)
    for k in range(3): ax[2].plot(*X[r == k].T, ".", ms=1.6, color=cores[k])
    for s, L in separatrizes(grad, P, J, .02, 170):
        L = L[(abs(L) < 2.4).all(1)]
        for a in ax[1:]:
            if s < 0 or a is ax[1]: a.plot(*L.T, color="k" if s < 0 else cores[1], lw=1.2 if s < 0 else .9)
    for p, j in zip(P, J): d = np.linalg.det(j); ax[1].plot(*p, "s" if d < 0 else "o", ms=3.5, color="w" if d < 0 else cores[1], mec="k", mew=.7)
    for a, t in zip(ax, ("os dados", "o gradiente da densidade", "as bacias")): a.set(xlim=(-2.4, 2.4), ylim=(-2.4, 2.4), aspect="equal"); limpa(a, t)
    salva(fig, "tov_bacias")


def fig_catarina():
    f, h, costa = catarina(); n = np.array(f.shape[:2]) - 1; tam = n * h
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 2.1), layout="constrained")
    for a, c, t in zip(ax, ((0, 0), (-4, 3)), ("visto do solo", "visto por quem anda com $(-4,3)$ m/s")):
        g = f - np.array(c); v = lambda x: np.stack([multilinear(g[..., k], np.clip(x.reshape(-1, 2) / h, 0, n)) for k in (0, 1)], -1).reshape(x.shape)
        textura(a, v, (0, 0), tam, 30, 300); a.plot(*costa.T, color=cores[0], lw=.9); I = indice(g); P, J = criticos(g); ang = 0
        print(t, "críticos", len(P), "selas", (np.linalg.det(J) < 0).sum(), "soma", I.sum(), "células com índice", np.count_nonzero(I))
        b = np.concatenate([g[:-1, 0], g[-1, :-1], g[:0:-1, -1], g[0, :0:-1]]); z = b[:, 0] + 1j * b[:, 1]; print("  índice do bordo", np.angle(np.roll(z, -1) / z).sum() / 2 / np.pi)
        d = np.linalg.det(J) < 0; a.plot(*(P[d] * h).T, "s", ms=3.2, color="w", mec="k", mew=.7); a.plot(*(P[~d] * h).T, "o", ms=3.4, color=cores[1], mec="k", mew=.7)
        a.set(xlim=(0, tam[0]), ylim=(0, tam[1])); limpa(a, t)
    salva(fig, "tov_catarina")


def giros(x, t):
    A, e, w = .1, .25, 2 * np.pi / 10; a = e * np.sin(w * t); b = 1 - 2 * a; f = a * x[..., 0]**2 + b * x[..., 0]
    return np.stack([-np.pi * A * np.sin(np.pi * f) * np.cos(np.pi * x[..., 1]), np.pi * A * np.cos(np.pi * f) * np.sin(np.pi * x[..., 1]) * (2 * a * x[..., 0] + b)], -1)


def fig_ftle():
    X, Y = np.meshgrid(np.linspace(0, 2, 401), np.linspace(0, 1, 201), indexing="ij"); fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.05), layout="constrained")
    textura(ax[0], lambda x: giros(x, 0.), (0, 0), (2, 1), 30, 260); limpa(ax[0], "o campo em $t=0$")
    for a, T in zip(ax[1:], (5, 15)):
        s = ftle(giros, X, Y, 0., T, 20 * T); print(T, "ftle", s.min(), s.max(), "fator", np.exp(s.max() * T)); a.imshow(s.T, origin="lower", extent=(0, 2, 0, 1), cmap="gray_r", vmin=0); limpa(a, f"expoente, $T={T}$")
    salva(fig, "tov_ftle")


def tab_ruido():
    """Ruído em v = (z - 0,7)(z + 0,7) conj(z), com índices +1, +1 e -1."""
    n = 65; e = np.linspace(-1.5, 1.5, n) + .003; x, y = np.meshgrid(e, e, indexing="ij"); z = x + 1j * y; w = (z - .7) * (z + .7) * z.conj(); V = np.stack([w.real, w.imag], -1)
    print("menor módulo no bordo", abs(np.r_[w[0], w[-1], w[:, 0], w[:, -1]]).min())
    for s in (0, .02, .05, .1, .2, .4):
        r = []
        for k in range(20): I = indice(V + s * np.random.default_rng(k).standard_normal(V.shape)); r.append(((I > 0).sum(), (I < 0).sum(), I.sum()))
        print(s, np.mean(r, 0), "soma min/max", min(q[2] for q in r), max(q[2] for q in r))


if __name__ == "__main__":
    principal(globals(), [fig_classes, fig_bacias, fig_catarina, fig_ftle, tab_ruido])
