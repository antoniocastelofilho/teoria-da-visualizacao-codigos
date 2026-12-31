"""Gera as figuras e os números das tabelas do capítulo 4."""
from figuras_base import *
from cielab import srgb
from desenho3d import Camera, desenha, normais
from projeta import projeta

RT, rt = 1., .42


def toro(n, m):
    u, v = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.arange(m) * 2 * np.pi / m, indexing="ij")
    P = np.stack([(RT + rt * np.cos(v)) * np.cos(u), (RT + rt * np.cos(v)) * np.sin(u), rt * np.sin(v)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij"); k = lambda a, b: ((a % n) * m + b % m).ravel()
    q = [k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)]
    return P, np.r_[np.stack(q[:3], 1), np.stack([q[0], q[2], q[3]], 1)]


def fig_perspectiva():
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained")
    y = np.arange(0, 11.)
    seg = [np.array([[-1, a, 0], [1, a, 0]]) for a in y] + [np.array([[s, 0, 0], [s, 10, 0]]) for s in (-1., 1.)]
    olho = np.array([.8, -3, 2.2]); alvo = np.array([0, 4, 0.])
    w = (olho - alvo) / np.linalg.norm(olho - alvo); u = np.cross((0, 0, 1), w); u /= np.linalg.norm(u); v = np.cross(w, u)
    for s in seg:
        ax[0].plot(s @ u, s @ v, color=cores[0], lw=1); q, _ = projeta(s, olho, alvo); ax[1].plot(*q.T, color=cores[0], lw=1)
    q, _ = projeta(np.array([[1., 1e5, 0], [-1, 1e5, 0], [-1, 10, 0], [1, 10, 0]]), olho, alvo)
    ax[1].plot(*q[[2, 1]].T, color="0.6", lw=.7, ls=":"); ax[1].plot(*q[[3, 0]].T, color="0.6", lw=.7, ls=":"); ax[1].plot(*q[0], "o", ms=4, color=cores[1])
    for a, t in zip(ax, ("ortográfica", "perspectiva")): a.set_aspect("equal"); limpa(a, t)
    t = np.linspace(0, 1, 200)
    for r in (1, 2, 4, 16):
        s = t / ((1 - t) * r + t); ax[2].plot(t, s, color=cores[0], lw=1, alpha=.4 + .15 * np.log2(r)); ax[2].text(.62, .62 / (.38 * r + .62) + .02, str(r), fontsize=7, ha="right")
    ax[2].set(xlabel="fração $q$ na tela", title="fração $s$ no espaço", xticks=[0, 1], yticks=[0, 1])
    salva(fig, "cen_perspectiva")


def fig_pizza():
    f = np.array([.25, .15, .1, .25, .15, .1]); b = 2 * np.pi * (np.r_[0, f.cumsum()] - .125)
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.5), layout="constrained")
    for a, g in zip(ax, (0, 45, 65)):
        c = np.cos(np.radians(g)); ang = np.unwrap(np.arctan2(c * np.sin(b), np.cos(b)))
        print(g, "graus; fração aparente do ângulo", (np.diff(ang) / 2 / np.pi).round(3))
        for i in range(6):
            t = np.linspace(b[i], b[i + 1], 60); a.fill(np.r_[0, np.cos(t)], c * np.r_[0, np.sin(t)], color=[cores[0], "0.8", "0.6"][i % 3], ec="w", lw=1)
        a.set(aspect="equal", ylim=(-1.05, 1.05)); limpa(a, f"inclinação de ${g}^\\circ$")
    salva(fig, "cen_pizza")


def fig_silhueta():
    P, T = toro(160, 80); w = np.array([0, -np.sin(np.radians(62)), np.cos(np.radians(62))])
    cam = Camera(6 * w, (0, 0, 0), abertura=0, altura=2.6, tam=(420, 330))
    u = np.linspace(0, 2 * np.pi, 500); U, V = np.meshgrid(u, u)
    N = np.stack([np.cos(V) * np.cos(U), np.cos(V) * np.sin(U), np.sin(V)], -1)
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.6), layout="constrained", width_ratios=(1.27, 1.27, 1))
    ax[0].imshow(desenha(cam, P, T, ks=.1)); limpa(ax[0], "a superfície")
    for c in ax[2].contour(U / np.pi, V / np.pi, N @ w, [0], colors=cores[1], linewidths=1.2).allsegs[0]:
        a, b = c.T * np.pi; X = np.stack([(RT + rt * np.cos(b)) * np.cos(a), (RT + rt * np.cos(b)) * np.sin(a), rt * np.sin(b)], -1)
        q, _ = cam.projeta(X); ax[1].plot(*q.T, color=cores[1], lw=1.2)
    ax[1].set(xlim=(0, 420), ylim=(330, 0), aspect="equal"); limpa(ax[1], "a imagem do contorno")
    ax[2].set(xlabel="$u/\\pi$", ylabel="$v/\\pi$", title="o contorno", xticks=[0, 1, 2], yticks=[0, 1, 2], aspect="equal")
    salva(fig, "cen_silhueta")


def fig_luz():
    w = np.array([0, -.75, .8]); cam = Camera(6 * w, (0, 0, 0), abertura=0, altura=2.5, tam=(300, 240))
    fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.25), layout="constrained")
    for a, (n, m), N, k, t in zip(ax, ((24, 12), (24, 12), (24, 12), (160, 80)), (False, None, None, None), (0, 0, .5, .5), ("face", "vértice", "com brilho", "malha fina")):
        P, T = toro(n, m); a.imshow(desenha(cam, P, T, N=N, ks=k, brilho=60)); limpa(a, t)
    salva(fig, "cen_luz")


def fig_sombra():
    n = 260; y, x = np.mgrid[1:-1:n * 1j, -1:1:n * 1j]; r2 = x**2 + y**2; dentro = r2 < 1
    z = np.sqrt(np.clip(1 - r2, 0, 1)); luz = np.array([-.5, .6, .62]); luz /= np.linalg.norm(luz)
    I = .15 + .85 * np.clip(x * luz[0] + y * luz[1] + z * luz[2], 0, 1)
    f = .5 + .5 * np.sin(5 * x) * np.cos(4 * y)
    lin = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055)**2.4); cod = lambda l: np.where(l <= .0031308, 12.92 * l, 1.055 * l**(1 / 2.4) - .055)
    h = np.radians(250 - 210 * f); mat = srgb(np.stack([np.full_like(f, 72), 38 * np.cos(h), 38 * np.sin(h)], -1))
    fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.4), layout="constrained")
    cz = np.repeat(cod(.03 + .9 * f)[..., None], 3, -1)
    for a, c, i, t in zip(ax, (cz, cz, plt.get_cmap("viridis")(f)[..., :3], mat), (1, I, I, I), ("cinza, sem luz", "cinza", "viridis", "só o matiz")):
        img = cod(lin(c) * (np.ones_like(I) * i)[..., None]); img[~dentro] = 1; a.imshow(img); limpa(a, t)
    salva(fig, "cen_sombra")


def fig_transparencia():
    g = np.random.default_rng(2); n = 2500
    A, B = g.normal(0, 1, (n, 2)), g.normal(0, 1, (n, 2)); X = np.r_[A, B]; c = np.array([cores[0]] * n + [cores[1]] * n)
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.65), layout="constrained")
    for a, o, t in zip(ax, (np.arange(2 * n), np.r_[n:2 * n, :n], g.permutation(2 * n)), ("azul primeiro", "laranja primeiro", "ordem sorteada")):
        a.scatter(*X[o].T, c=c[o], s=9, alpha=.3, lw=0, rasterized=True); a.set(aspect="equal", xlim=(-3, 3), ylim=(-3, 3)); limpa(a, t)
    salva(fig, "cen_transparencia")


def tab_profundidade():
    for n, F in ((.001, 1000), (.1, 1000), (1, 1000), (1, 100)):
        m = 2**24 - 1; print(n, F, [f"{z}: {z * z * (1 / n - 1 / F) / m:.2g}" for z in (n, 10, F)])


def tab_cobertura():
    """Maior e médio erro da cobertura de um pixel por um semiplano."""
    g = np.random.default_rng(0); N = 20000
    t = g.random(N) * 2 * np.pi; d = np.stack([np.cos(t), np.sin(t)], 1); p = g.random((N, 2)); c = (d * p).sum(1)
    def media(k):
        a = (np.arange(k) + .5) / k; q = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2); return ((q @ d.T) < c).mean(0)
    # área exata: integral da distribuição da soma de duas uniformes
    s = np.sort(abs(d), 1); b = c - np.minimum(d, 0).sum(1); m1, m2 = s.T; m1 = np.maximum(m1, 1e-9); f = lambda x: np.maximum(x, 0)**2
    ex = (f(b) - f(b - m1) - f(b - m2) + f(b - m1 - m2)) / (2 * m1 * m2)
    for k in (1, 2, 4, 8, 16):
        e = abs(media(k) - ex); mc = abs((np.einsum("nsi,ni->ns", g.random((4000, k * k, 2)), d[:4000]) < c[:4000, None]).mean(1) - ex[:4000])
        print(k, f"maior {e.max():.3f} cota {(2 * k - 1) / 2 / k**2:.3f} rms {np.sqrt((e**2).mean()):.4f} sorteio rms {np.sqrt((mc**2).mean()):.4f}")
    for m in (255,):
        print("contagem máxima", max(N for N in range(1, 400) if (N / (N + 1))**N / (N + 1) >= 1 / m))


if __name__ == "__main__":
    principal(globals(), [fig_perspectiva, fig_pizza, fig_silhueta, fig_luz, fig_sombra, fig_transparencia, tab_profundidade, tab_cobertura])
