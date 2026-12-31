"""Gera as figuras e os números das tabelas do capítulo 9."""
from figuras_base import *
from anisotropia import anisotropia
from degenerados import degenerados, desvio, direcao
from estrutura import estrutura
from mistura import mistura


def superquadrica(l, gama=3., m=30):
    """Superfície do glifo com semieixos l: gama = 0 dá o elipsoide."""
    a, b, c = l; s = a + b + c; cl, cp = (a - b) / s, 2 * (b - c) / s
    t, f = np.meshgrid(np.linspace(0, 2 * np.pi, 2 * m), np.linspace(0, np.pi, m), indexing="ij"); e = lambda x, k: np.sign(x) * abs(x)**k
    linear = cl >= cp; p, q = ((1 - cp)**gama, (1 - cl)**gama) if linear else ((1 - cl)**gama, (1 - cp)**gama)
    u, v, w = e(np.cos(t), p) * e(np.sin(f), q), e(np.sin(t), p) * e(np.sin(f), q), e(np.cos(f), q)
    X = np.stack([w, u, v] if linear else [u, v, w], -1); return X * np.array(l)


def fig_glifos():
    casos = [(1, .2, .2), (1, .6, .2), (.8, .8, .15), (.6, .6, .6)]; fig = plt.figure(figsize=(LARG, 1.9)); Q = np.linalg.qr(np.random.default_rng(4).standard_normal((3, 3)))[0]; luz = np.array([.3, -.6, .74])
    for g in (0, 1):
        for k, l in enumerate(casos):
            ax = fig.add_axes([k / 4, .46 * (1 - g) - .02, .25, .5], projection="3d"); X = superquadrica(np.array(l), 3. * g) @ Q.T
            a, b = X[1:, :-1] - X[:-1, 1:], X[1:, 1:] - X[:-1, :-1]; N = np.cross(a, b); N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-12; N *= np.sign((N * (X[1:, 1:] + X[:-1, :-1])).sum(-1, keepdims=True))
            c = .25 + .75 * np.clip(N @ luz, 0, 1); cor = np.array(plt.matplotlib.colors.to_rgb(cores[0])); C = np.concatenate([np.clip(c[..., None] * (.35 + .75 * cor), 0, 1), np.ones(c.shape + (1,))], -1)
            ax.plot_surface(*np.moveaxis(X, -1, 0), facecolors=C, rstride=1, cstride=1, shade=False, linewidth=0, antialiased=False); ax.set(xlim=(-.62, .62), ylim=(-.62, .62), zlim=(-.62, .62)); ax.set_box_aspect((1, 1, 1)); ax.view_init(20, -60); ax.axis("off")
            if g: print(l, "FA e pesos", *[np.round(v, 2) for v in anisotropia(np.diag(np.array(l, float)))[1:]])
    salva(fig, "ten_glifos")


def elipse(D, n=80):
    t = np.linspace(0, 2 * np.pi, n); return np.stack([np.cos(t), np.sin(t)], -1) @ D


def fig_mistura():
    R = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); A = R(.2) @ np.diag([1., .12]) @ R(.2).T; B = R(1.65) @ np.diag([1., .12]) @ R(1.65).T
    fig, ax = plt.subplots(2, 1, figsize=(LARG, 1.75), layout="constrained")
    for a, f, t in zip(ax, (lambda s: (1 - s) * A + s * B, lambda s: mistura(A, B, s)), ("média das matrizes", "média dos logaritmos")):
        for k, s in enumerate(np.linspace(0, 1, 7)): M = f(s); a.fill(*(elipse(M) + [2.15 * k, 0]).T, color=cores[0], alpha=.35 + .1 * (k in (0, 6)), lw=0); a.plot(*(elipse(M) + [2.15 * k, 0]).T, color=cores[0], lw=.9); print(t, round(s, 2), "det", np.linalg.det(M).round(3), "autovalores", np.linalg.eigvalsh(M).round(3))
        a.set(aspect="equal", xlim=(-1.2, 14.1), ylim=(-1.05, 1.05)); a.axis("off"); a.set_title(t, fontsize=8, pad=1)
    salva(fig, "ten_mistura")


def riscas(ang, n, m=22, semente=0):
    """Convolução em linha de um campo de direções (sem sentido), com ângulo ang(x) em [0, n)^2."""
    R = np.random.default_rng(semente).random((n, n)); x0 = np.stack(np.indices((n, n)), -1) + .0; S = R.copy()
    for sinal in (1, -1):
        x, d = x0.copy(), None
        for _ in range(m):
            t = ang(x); e = np.stack([np.cos(t), np.sin(t)], -1)
            if d is None: d = sinal * e
            else: d = e * np.where((e * d).sum(-1, keepdims=True) < 0, -1, 1)
            x = np.clip(x + d, 0, n - 1); i = np.rint(x).astype(int); S += R[i[..., 0], i[..., 1]]
    S -= S.mean(); return np.clip(.5 + S / 4 / S.std(), 0, 1)


def radiais(d):
    """Ângulos t em que o autovetor principal é radial: arg d(t) = 2t (módulo 2 pi)."""
    t = np.linspace(0, 2 * np.pi, 7201); z = d(np.cos(t), np.sin(t)) * np.exp(-2j * t); i = np.nonzero((z.imag[1:] * z.imag[:-1] <= 0) & (z.real[1:] > 0))[0]; return t[i]


def fig_degenerados():
    casos = {"cunha, uma linha radial": lambda x, y: x + 1j * y, "cunha, três linhas radiais": lambda x, y: x + 4j * y, "trissetor": lambda x, y: x - 1j * y}
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained"); n = 300
    for a, (t, d) in zip(ax, casos.items()):
        ang = lambda x: np.angle(d(*np.moveaxis((x - n / 2 + .5) / n * 2, -1, 0))) / 2; a.imshow(.5 + .5 * riscas(ang, n).T, cmap="gray", vmin=0, vmax=1, origin="lower", extent=(-1, 1, -1, 1)); r = radiais(d); print(t, np.degrees(r).round(1))
        for u in r: a.plot([0, .97 * np.cos(u)], [0, .97 * np.sin(u)], color=cores[1], lw=1.2)
        a.plot(0, 0, "o", ms=3, color="k"); limpa(a, t)
    salva(fig, "ten_degenerados")


def digital(n=256):
    """Textura orientada com dois centros (cunhas) e dois trissetores conhecidos."""
    c = np.array([[.38, .62], [.62, .38]]) * n; t = np.array([[.2, .25], [.8, .75]]) * n; Z = lambda x: x[..., 0] + 1j * x[..., 1]
    def ang(x):
        z = Z(x); return (sum(np.angle(z - Z(p)) for p in c) - sum(np.angle(z - Z(p)) for p in t)) / 2 + .3
    return ang, c, t


def fig_digital():
    n = 256; ang, c, t = digital(n); I = riscas(ang, n, 14); S = estrutura(I, 1., 7.); P, k = degenerados(S); x = np.stack(np.indices((n, n)), -1); borda = 12
    ok = ((P > borda) & (P < n - borda)).all(1); P, k = P[ok], k[ok]; print("degenerados", list(zip(P.round(1).tolist(), k))); print("verdadeiros", c.tolist(), t.tolist())
    for q, s in [(p, .5) for p in c] + [(p, -.5) for p in t]: print("  distância", s, np.linalg.norm(P[k == s] - q, axis=1).min().round(1))
    est = direcao(S) + np.pi / 2; e = est - ang(x); e = np.degrees(abs((e + np.pi / 2) % np.pi - np.pi / 2)); print("erro de direção: mediana", np.median(e).round(2), "graus; 95%", np.percentile(e, 95).round(2)); f = np.linalg.norm(desvio(S), axis=-1) * 2 / np.trace(S, axis1=-2, axis2=-1)
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained"); ax[0].imshow(I.T, cmap="gray", origin="lower"); limpa(ax[0], "a imagem"); q = x[8::16, 8::16].reshape(-1, 2); a = est[tuple(q.T)]; d = np.stack([np.cos(a), np.sin(a)], -1) * 6
    ax[1].plot(*np.stack([q - d, q + d], 1).transpose(2, 1, 0), color=cores[0], lw=.9)
    ax[2].imshow(f.T, cmap="gray", origin="lower", vmin=0, vmax=1); limpa(ax[1], "a direção estimada"); limpa(ax[2], "a coerência")
    for u in ax[1:]: u.plot(*P[k > 0].T, "o", ms=4, color=cores[1], mec="k", mew=.7); u.plot(*P[k < 0].T, "^", ms=4, color="w", mec="k", mew=.7); u.set(xlim=(0, n), ylim=(0, n), aspect="equal")
    salva(fig, "ten_digital")


def tab_ruido():
    """Anisotropia fracionária e maior autovalor de um tensor isotrópico e de um linear, com ruído."""
    g = np.random.default_rng(0); m = 20000
    for s in (0, .05, .1, .2, .3):
        E = g.standard_normal((m, 3, 3)); E = s * np.sqrt(.5) * (E + E.transpose(0, 2, 1)); r = []
        for D in (np.eye(3), np.diag([1.7, .3, .3])):
            l, E_ = np.linalg.eigh(D + E); fa = np.sqrt(1.5 * l.var(1) * 3 / (l**2).sum(1)); r += [l[:, 2].mean(), fa.mean()]; ang = np.degrees(np.arccos(np.clip(abs(E_[:, 0, 2]), 0, 1)))
        print(s, np.round(r, 3), "ângulo médio (linear)", ang.mean().round(2))


if __name__ == "__main__":
    principal(globals(), [fig_glifos, fig_mistura, fig_degenerados, fig_digital, tab_ruido])
