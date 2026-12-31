"""Gera as figuras e os números das tabelas do capítulo 3."""
from figuras_base import *
from cielab import cielab, deuteranopia, srgb
from paleta import paleta
from uniformiza import uniformiza
from scipy.optimize import nnls
from scipy.spatial import ConvexHull

T = np.linspace(0, 1, 256)
arco = lambda t: np.stack([np.clip(1.5 - abs(4 * t - c), 0, 1) for c in (3, 2, 1)], -1)
tabela = lambda nome: plt.get_cmap(nome)(T)[:, :3]
cinza = uniformiza(np.stack([np.linspace(0, 1, 4000)] * 3, 1))
arco_unif = uniformiza(arco(np.linspace(0, 1, 4000)))


def cie(l):
    """Aproximação das curvas de 1931 (Wyman, Sloan e Shirley, 2013)."""
    g = lambda a, m, s1, s2: a * np.exp(-.5 * ((l - m) / np.where(l < m, s1, s2))**2)
    return np.stack([g(1.056, 599.8, 37.9, 31) + g(.362, 442, 16, 26.7) + g(-.065, 501.1, 20.4, 26.2),
                     g(.821, 568.8, 46.9, 40.5) + g(.286, 530.9, 16.3, 31.1),
                     g(1.217, 437, 11.8, 36) + g(.681, 459, 26, 13.8)])


def fig_metameros():
    l = np.arange(390, 721, 1.)
    A = cie(l)
    s1 = np.ones_like(l)
    alvo = A @ s1
    picos = np.stack([np.exp(-.5 * ((l - m) / 9)**2) for m in (450, 540, 610)], 1)
    p, resto = nnls(A @ picos, alvo)
    s2 = picos @ p
    print("pesos", p.round(2), "resíduo", resto, "respostas", (A @ s1).round(2), (A @ s2).round(2))
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 1.7), layout="constrained")
    for c, cor, n in zip(A, (cores[1], cores[2], cores[0]), ("$a_1$", "$a_2$", "$a_3$")):
        ax[0].plot(l, c, color=cor); ax[0].text(l[c.argmax()], c.max() + .06, n, color=cor, ha="center")
    ax[1].plot(l, s1, color=cores[0]); ax[1].plot(l, s2, color=cores[1])
    ax[0].set_title("curvas de resposta"); ax[1].set_title("dois espectros, a mesma cor")
    for a in ax:
        a.set_xlabel("comprimento de onda (nm)"); a.set_xlim(390, 720)
    ax[0].set_ylim(0, 2.1); ax[1].set_ylim(0, 3.8)
    salva(fig, "cor_metameros")


def fig_escalas():
    fig, ax = plt.subplots(2, 4, figsize=(LARG, 1.85), layout="constrained", height_ratios=[1, 4], sharex=True)
    for a, c, t in zip(ax.T, (arco(T), arco_unif, tabela("viridis"), cinza), ("arco-íris", "arco-íris uniforme", "viridis", "cinza")):
        a[0].imshow(c[None], aspect="auto", extent=(0, 1, 0, 1)); a[0].set_yticks([]); a[0].set_title(t); a[0].tick_params(bottom=False)
        L = cielab(c); v = np.linalg.norm(np.diff(L, axis=0), axis=1) * 255
        a[1].plot(T, L[:, 0], color="0.2", lw=1.2); a[1].plot(T[1:], v / 10, color=cores[1], lw=.9)
        a[1].set_ylim(0, 105); a[1].set_xticks([0, 1]); a[1].set_yticks([0, 50, 100] if a is ax[0] or a[0] is ax[0, 0] else [])
    ax[1, 0].set_ylabel("$L^*$ e $v/10$")
    salva(fig, "cor_escalas")


def tab_escalas():
    for nome, c in (("arco-íris", arco(T)), ("arco uniforme", arco_unif), ("viridis", tabela("viridis")), ("cividis", tabela("cividis")), ("RdBu", tabela("RdBu")), ("cinza", cinza)):
        L = cielab(c); D = np.diff(L, axis=0); v = np.linalg.norm(D, axis=1)
        inv = np.count_nonzero(np.diff(np.sign(D[:, 0][abs(D[:, 0]) > 1e-3])))
        def confunde(C):
            """maior distância na escala entre duas cores a menos de 5 unidades"""
            d = np.linalg.norm(C[:, None] - C, axis=-1); i, j = np.nonzero(d < 5); return abs(i - j).max() / 255
        print(f"{nome:14s} S {v.sum():.0f} razão {v.max() / v.min():.1f} inversões {inv} L* {L[0, 0]:.0f} {L[-1, 0]:.0f}"
              f" confunde {confunde(L):.2f} deut {confunde(cielab(deuteranopia(c))):.2f} cinza {confunde(L[:, :1]):.2f}")


def fig_bordas():
    n = 260
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    f = np.hypot(x, y) / np.sqrt(2)
    fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.45), layout="constrained")
    for a, c, t in zip(ax, (arco(T), tabela("viridis")), ("arco-íris", "viridis")):
        a.imshow(np.stack([np.interp(f, T, k) for k in c.T], -1), origin="lower"); limpa(a, t)
    for a, c in zip(ax[2:], (arco(T), tabela("viridis"))):
        L = cielab(np.stack([np.interp(f, T, k) for k in c.T], -1))
        g = np.sqrt(sum((np.gradient(L[..., k], 1 / n)[e])**2 for k in range(3) for e in (0, 1)))
        a.imshow(g, origin="lower", cmap="gray_r", vmin=0, vmax=900); limpa(a, "variação da cor")
    salva(fig, "cor_bordas")


def candidatas():
    g = np.linspace(0, 1, 33)
    s = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    L = cielab(s); k = (L[:, 0] >= 35) & (L[:, 0] <= 80)
    return s[k], L[k]


def fig_paletas():
    s, L = candidatas()
    D = cielab(deuteranopia(s))
    ini = np.linalg.norm(L - cielab(np.array([0, .447, .698])), axis=1).argmin()
    g = np.linspace(0, 1, 33); cubo = cielab(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1))
    print("candidatas", len(s), "volume (fecho convexo, cota)", ConvexHull(L).volume)
    menor = lambda C: min(np.linalg.norm(C[i] - C[j]) for i in range(len(C)) for j in range(i))
    # distância conjunta: a menor das duas visões
    def conjunta(n):
        e = [ini]; d = np.full(len(s), np.inf)
        while len(e) < n:
            k = e[-1]; d = np.minimum(d, np.minimum(np.linalg.norm(L - L[k], axis=1), np.linalg.norm(D - D[k], axis=1))); e.append(int(d.argmax()))
        return e
    for n in (4, 6, 8, 10, 15, 20):
        e, m = paleta(L, n, ini); c = conjunta(n)
        print(n, f"normal {m:.0f} (deut {menor(D[e]):.0f})  conjunta {menor(L[c]):.0f} (deut {menor(D[c]):.0f})")
    t10 = np.array(plt.get_cmap("tab10").colors); print("tab10", menor(cielab(t10)).round(), menor(cielab(deuteranopia(t10))).round())
    e, _ = paleta(L, 8, ini); c = conjunta(8)
    fig, ax = plt.subplots(2, 2, figsize=(LARG, 1.35), layout="constrained")
    for j, (q, t) in enumerate(((s[e], "só a visão comum"), (s[c], "as duas visões"))):
        for i, (r, n) in enumerate(((q, "comum"), (deuteranopia(q), "sem cones M"))):
            ax[i, j].imshow(r[None], aspect="auto"); limpa(ax[i, j]); ax[i, j].spines[:].set_visible(False)
            if j == 0: ax[i, j].set_ylabel(n, rotation=0, ha="right", va="center")
        ax[0, j].set_title(t)
    salva(fig, "cor_paletas")


def tab_gama():
    luz = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055)**2.4)
    for k in (10, 26, 50, 128, 254):
        a, b = luz(np.array([k, k + 1]) / 255); print("nível", k, f"luz {a:.4f} degrau relativo {b / a - 1:.3f}; linear 8 bits ali {1 / 255 / a:.3f}")
    print("L* do cinza 128", cielab(np.full(3, 128 / 255))[0].round(1), "188", luz(np.array(188 / 255)).round(3))
    v, g = np.array([.85, .15, .15]), np.array([.35, .48, .10])
    print("vermelho/verde", np.linalg.norm(cielab(v) - cielab(g)), np.linalg.norm(cielab(deuteranopia(v)) - cielab(deuteranopia(g))))


def fig_contexto():
    """Dois quadrados iguais e as faixas de Mach, com a resposta do modelo."""
    n = 400
    fundo = np.tile(np.linspace(.12, .88, n), (n // 2, 1))
    for a in (50, 270): fundo[60:140, a:a + 80] = .5
    x = np.linspace(-6, 6, 1201); I = np.clip((x + 3) / 6, 0, 1)
    u = np.arange(-5, 5.01, .01); k = np.exp(-u**2 / 2); k /= k.sum()
    R = I - np.convolve(np.pad(I, len(k) // 2, mode="edge"), k, mode="valid")
    print("pico", R.max(), "previsto", 1 / 6 / np.sqrt(2 * np.pi))
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.45), layout="constrained")
    ax[0].imshow(fundo, cmap="gray", vmin=0, vmax=1); limpa(ax[0], "dois quadrados iguais")
    ax[1].imshow(np.tile(.2 + .6 * I, (600, 1)), cmap="gray", vmin=0, vmax=1); limpa(ax[1], "duas faixas que não existem")
    ax[2].plot(x, I, color="0.2"); ax[2].plot(x, 5 * R, color=cores[1]); ax[2].set_xlabel("$x/\\sigma$"); ax[2].set_title("$I$ e $5R$")
    salva(fig, "cor_contexto")


def fig_normaliza():
    """Dois mapas de relevância, com a escala própria e com a escala comum."""
    from scipy.ndimage import gaussian_filter
    y, x = np.mgrid[0:1:80j, 0:1:80j]
    g = np.random.default_rng(4)
    r = [gaussian_filter(g.standard_normal((80, 80)), 6) for _ in range(2)]; r = [q / q.std() for q in r]
    a = np.exp(-((x - .4)**2 + (y - .55)**2) / .02) + .02 * r[0]
    b = .02 * r[1]
    print("amplitudes", np.ptp(a), np.ptp(b))
    fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.45), layout="constrained")
    for e, c, t, lim in zip(ax, (a, b, a, b), ("A, escala própria", "B, escala própria", "A, escala comum", "B, escala comum"), (None, None, 1, 1)):
        e.imshow(c, cmap="viridis", **({} if lim is None else dict(vmin=min(a.min(), b.min()), vmax=a.max()))); limpa(e, t)
    salva(fig, "cor_normaliza")


def tab_cones():
    """Respostas dos cones L e M ao longo das escalas (matriz de Hunt, Pointer e Estevez)."""
    H = np.array([[.4002, .7076, -.0808], [-.2263, 1.1653, .0457], [0, 0, .9182]])
    import cielab as m
    luz = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055)**2.4)
    for n in ("arco-íris", "viridis", "cividis", "magma"):
        c = arco(T) if n == "arco-íris" else tabela(n)
        q = luz(c) @ m.M.T @ H.T
        print(n, "menor variação de L, M, S:", np.diff(q, axis=0).min(0).round(5), "quedas", (np.diff(q, axis=0) < 0).sum(0))
    p = np.linalg.solve(m.M, cie(np.array([500.]))[:, 0]); print("500 nm nas primárias da tela", p.round(2))


if __name__ == "__main__":
    principal(globals(), [fig_metameros, fig_escalas, tab_escalas, fig_bordas, fig_paletas, tab_gama, fig_contexto, fig_normaliza, tab_cones])
