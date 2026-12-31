"""Gera as figuras e os números das tabelas do capítulo 5."""
from itertools import permutations, product
from matplotlib.collections import LineCollection
from figuras_base import *
from marching_squares import marching_squares
from marching_cubes import TABELA, marching_cubes
from marching_tetraedros import marching_tetraedros
from lacos import CANTO, FACES, lacos
from celulas_ativas import celulas_ativas, piramide
from medidas_malha import medidas_malha
from classificador import classificador
from desenho3d import Camera, desenha, unit


def segmentos(a, S, cor, lw=1.2, **k):
    a.add_collection(LineCollection(S, colors=cor, linewidths=lw, **k))


def curvas(S):
    """Número de componentes conexas de um conjunto de segmentos."""
    pai = {}
    def raiz_(x):
        while pai[x] != x:
            x = pai[x]
        return x
    for s in S.round(9):
        a, b = map(tuple, s)
        pai.setdefault(a, a); pai.setdefault(b, b)
        pai[raiz_(a)] = raiz_(b)
    return len({raiz_(x) for x in pai})


# ---------------------------------------------------------------- figura 1: casos e célula ambígua
def fig_celulas():
    fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.45), layout="constrained")
    q = np.array([1, -.6, .7, -.8])                     # cantos em sentido anti-horário
    quad = lambda v: np.array([[v[0], v[3]], [v[1], v[2]]], float)
    e = np.linspace(0, 1, 201); U, V = np.meshgrid(e, e, indexing="ij")
    Z = q[0]*(1-U)*(1-V) + q[1]*U*(1-V) + q[2]*U*V + q[3]*(1-U)*V
    D = q[0] + q[2] - q[1] - q[3]
    print("sela", (q[0]*q[2] - q[1]*q[3]) / D)
    simples = np.array([1, .5, -.6, -.8])
    paineis = [(simples, marching_squares(quad(simples), 0), "sem ambiguidade"),
               (q, marching_squares(quad(q), 0, False), "separa"),
               (q, marching_squares(Z, 0) / 200, "bilinear"),
               (q, marching_squares(quad(q), 0), "com o decisor")]
    for a, (v, S, t) in zip(ax, paineis):
        a.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="0.6", lw=.7)
        segmentos(a, S, cores[1], 1.6)
        for (x, y), w in zip([(0, 0), (1, 0), (1, 1), (0, 1)], v):
            a.plot(x, y, "o", ms=5.5, mfc=cores[0] if w > 0 else "w", mec=cores[0], clip_on=False)
        a.set(aspect="equal", xlim=(-.1, 1.1), ylim=(-.1, 1.1)); limpa(a, t)
    ax[2].plot((q[0] - q[3]) / D, (q[0] - q[1]) / D, "kx", ms=5)
    salva(fig, "iso_celulas")


# ---------------------------------------------------------------- figura 2: a topologia e o passo da grade
def fig_topologia():
    f = lambda x, y: np.exp(-((x + .75)**2 + (y + .3)**2) / .5) + np.exp(-((x - .75)**2 + (y - .3)**2) / .5)
    t = np.linspace(-.3, .3, 601)
    print("valor na sela", f(0, 0))
    c = .55
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.35), layout="constrained")
    fino = np.linspace(0, 1, 401)
    Zf = f(*np.meshgrid(-2 + 4*fino, -1.2 + 2.4*fino, indexing="ij"))
    for a, N in zip(ax, (5, 10, 40)):
        x, y = np.linspace(-2, 2, N + 1), np.linspace(-1.2, 1.2, max(2, round(.6*N)) + 1)
        S = marching_squares(f(*np.meshgrid(x, y, indexing="ij")), c)
        S = S * [x[1] - x[0], y[1] - y[0]] + [-2, -1.2]
        segmentos(a, marching_squares(Zf, c) * [.01, .006] + [-2, -1.2], "0.6", .8)
        segmentos(a, S, cores[1], 1.4)
        a.plot(*map(np.ravel, np.meshgrid(x, y)), ".", color="0.35", ms=1.6 if N < 40 else .5)
        a.set(aspect="equal", xlim=(-1.75, 1.75), ylim=(-1.2, 1.2))
        limpa(a, f"$h={4/N:.1f}$: {curvas(S)} curva{'s' if curvas(S) > 1 else ''}".replace(".", "{,}"))
        print("N", N, "curvas", curvas(S))
    print("exata", curvas(marching_squares(Zf, c)))
    salva(fig, "iso_topologia")


# ---------------------------------------------------------------- figura 3: fronteira de decisão
def luas(n, rng, ruido=.28):
    t, y = np.pi * rng.random(n), np.arange(n) % 2
    X = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), .4 - np.sin(t)])
    return X + ruido * rng.normal(size=(n, 2)), y


def fig_fronteira():
    rng = np.random.default_rng(7)
    X, y = luas(200, rng)
    a0, b0, n = np.array([-1.7, -1.5]), np.array([2.7, 1.9]), (89, 69)
    h = (b0 - a0) / (np.array(n) - 1)
    G = np.stack(np.meshgrid(*[np.linspace(a0[e], b0[e], n[e]) for e in (0, 1)], indexing="ij"), -1)
    p = classificador(X, y, G.reshape(-1, 2)).reshape(n)
    S0 = marching_squares(p, .5) * h + a0
    B, todas = [], []
    for _ in range(200):
        i = rng.integers(200, size=200)
        B.append(classificador(X[i], y[i], G.reshape(-1, 2)).reshape(n))
        todas.append(marching_squares(B[-1], .5) * h + a0)
    s = np.std(B, 0)
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 2.0), layout="constrained")
    for k, m in ((0, "o"), (1, "^")):
        ax[0].plot(*X[y == k].T, m, ms=2.6, mfc="none" if k else cores[0], mec=cores[0] if k == 0 else cores[1], mew=.6)
    segmentos(ax[0], S0, "k", 1.4)
    for S in todas[:40]:
        segmentos(ax[1], S, "0.55", .35)
    segmentos(ax[1], S0, "k", 1.4)
    ext = (a0[0], b0[0], a0[1], b0[1])
    for a, t in zip(ax, ("dados e fronteira", "40 reamostragens")):
        a.set(aspect="equal", xlim=ext[:2], ylim=ext[2:]); limpa(a, t)
    # deslocamento previsto (desvio de p / gradiente) e medido ao longo da normal
    g = np.stack(np.gradient(p, *h), -1)
    def em(Z, x):                                       # interpolação bilinear
        u = (x - a0) / h; i = np.clip(np.floor(u).astype(int), 0, np.array(n) - 2); r = u - i
        r = r.reshape(r.shape + (1,) * (Z.ndim - 2))
        q = lambda di, dj: Z[i[:, 0] + di, i[:, 1] + dj]
        return (q(0,0)*(1-r[:,0])*(1-r[:,1]) + q(1,0)*r[:,0]*(1-r[:,1]) + q(0,1)*(1-r[:,0])*r[:,1] + q(1,1)*r[:,0]*r[:,1])
    x = S0.mean(1); x = x[(x > a0 + .3).all(1) & (x < b0 - .3).all(1)]
    gr = em(g, x); m = np.linalg.norm(gr, axis=1); nor = gr / m[:, None]
    prev = em(s, x) / m
    T = np.linspace(-.8, .8, 161); med = []
    for q, w in zip(x, nor):
        L = q + T[:, None] * w
        L = np.clip(L, a0, b0 - 1e-9)
        d = []
        for Z in B:
            v = em(Z, L) - .5; k = np.flatnonzero(v[:-1] * v[1:] <= 0)
            if len(k):
                r = k + v[k] / (v[k] - v[k+1]); r = T[0] + r * .01
                d.append(r[abs(r).argmin()])
        med.append(np.std(d))
    med = np.array(med)
    print("fronteira: gradiente min/max %.2f %.2f; previsto min/med/max %.3f %.3f %.3f" % (m.min(), m.max(), prev.min(), np.median(prev), prev.max()))
    print("medido min/med/max %.3f %.3f %.3f correlação %.2f" % (med.min(), np.median(med), med.max(), np.corrcoef(prev, med)[0, 1]))
    for nome, w in (("mais íngreme", m.argmax()), ("mais plano", m.argmin())):
        print(nome, x[w].round(2), "grad %.2f desvio p %.3f previsto %.3f medido %.3f" % (m[w], em(s, x)[w], prev[w], med[w]))
        ax[1].plot(*x[w], "o", ms=4, mfc="w", mec=cores[1], mew=1.2, zorder=5)
    salva(fig, "iso_fronteira")
    # logito ou probabilidade: mesma fronteira, erros de grade diferentes
    def dist(Z, c, k):
        S = marching_squares(Z[::k, ::k], c) * h * k + a0
        return np.abs(classificador(X, y, S.reshape(-1, 2)) - .5).max()
    lg = np.log(np.clip(p, 1e-12, 1) / np.clip(1 - p, 1e-12, 1))
    print("logito x prob, |p-1/2| max:", [(k, round(dist(p, .5, k), 4), round(dist(lg, 0, k), 4)) for k in (1, 2, 4)])


# ---------------------------------------------------------------- figura 4: os casos do cubo
def fig_casos():
    rot = [np.eye(3, dtype=int)[list(p)] * np.array(s)[:, None] for p in permutations(range(3)) for s in product((1, -1), repeat=3)]
    rot = [M for M in rot if round(np.linalg.det(M)) == 1]
    vistos, rep = set(), []
    for k in sorted(range(256), key=lambda k: bin(k).count("1")):
        if k in vistos:
            continue
        rep.append(k)
        for M in rot:
            q = ((CANTO * 2 - 1) @ M.T + 1) // 2 @ [1, 2, 4]
            d = sum((k >> i & 1) << int(q[i]) for i in range(8)); vistos |= {d, 255 - d}
    print("classes", len(rep), "triângulos na tabela", sum(map(len, TABELA)), "laços", sorted({len(q) for k in range(256) for q in lacos(k)}),
          "máx laços", max(len(lacos(k)) for k in range(256)), "máx triângulos", max(map(len, TABELA)))
    fig, ax = plt.subplots(3, 5, figsize=(LARG, 2.75), layout="constrained")
    cam = Camera((3.0, -1.7, 2.1), (.5, .5, .5), abertura=32, tam=(170, 170))
    pc, _ = cam.projeta(CANTO.astype(float))
    for k, a in zip(rep, ax.ravel()):
        P = np.array([(CANTO[i] + CANTO[j]) / 2 for t in TABELA[k] for i, j in t]).reshape(-1, 3)
        T = np.arange(len(P)).reshape(-1, 3)
        a.imshow(desenha(cam, P, T, (.80, .84, .90), N=False, ks=0, ka=.55, kd=.45) if len(T) else np.ones((170, 170, 3)))
        for i in range(8):
            for e in range(3):
                if not i >> e & 1:
                    a.plot(*pc[[i, i | 1 << e]].T, color="0.45", lw=.5)
            if k >> i & 1:
                a.plot(*pc[i], "o", color=cores[0], ms=3)
        limpa(a); a.set_xlabel(str(len(T)), fontsize=8, labelpad=1); a.set(xlim=(15, 155), ylim=(155, 15))
    salva(fig, "iso_casos")


# ---------------------------------------------------------------- tabela: ordem do erro em um toro
RT, rt = 1., .4
def toro(x): return rt**2 - (np.hypot(x[..., 0], x[..., 1]) - RT)**2 - x[..., 2]**2
def dist_toro(x): return np.abs(np.hypot(np.hypot(x[..., 0], x[..., 1]) - RT, x[..., 2]) - rt)
def normal_toro(x):
    q = np.hypot(x[..., 0], x[..., 1]); k = (q - RT) / q
    return unit(np.stack([x[..., 0] * k, x[..., 1] * k, x[..., 2]], -1))


def amostra(f, a, h, n):
    X = a + h * np.stack(np.indices(n), -1)
    return f(X)


def tab_toro():
    A0, V0 = 4 * np.pi**2 * RT * rt, 2 * np.pi**2 * RT * rt**2
    for N in (16, 32, 64, 128):
        h = 3.2 / N; a = np.array([-1.6, -1.6, -.8]) + [.003, .007, .011]; n = (N + 1, N + 1, N // 2 + 1)
        f = amostra(toro, a, h, n)
        P, T = marching_cubes(f, 0, celulas_ativas(piramide(f), 0)[0]); u = P; P = a + h * P
        chi, bordo, A, V = medidas_malha(P, T)
        G = np.stack(np.gradient(f, h, edge_order=2), -1)
        i = np.minimum(np.floor(u).astype(int), np.array(n) - 2); r = u - i; g = 0
        for q in np.ndindex(2, 2, 2):
            g = g + np.prod(np.where(q, r, 1 - r), -1)[:, None] * G[tuple((i + q).T)]
        ang = lambda p, q: np.degrees(np.arccos(np.clip((p * q).sum(-1), -1, 1)))
        eg = ang(-unit(g), normal_toro(P)).max()
        F = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); are = np.linalg.norm(F, axis=1) / 2
        ef = ang(unit(F), normal_toro(P[T].mean(1)))
        w = np.random.default_rng(0).dirichlet((1, 1, 1), 8)
        d = max(dist_toro(P).max(), dist_toro(np.einsum("kj,tje->kte", w, P[T])).max())
        print("toro N=%d chi=%d bordo=%d dist=%.2e area=%.2e vol=%.2e ang grad=%.3f face max=%.1f face medio(area)=%.2f T=%d Th2/A=%.3f"
              % (N, chi, bordo, d, 1 - A / A0, 1 - V / V0, eg, ef.max(), (ef * are).sum() / are.sum(), len(T), len(T) * h * h / A0))


def tab_contagem():
    # integral de |n1|+|n2|+|n3| no toro
    t = (np.arange(720) + .5) * np.pi / 360; U, W = np.meshgrid(t, t, indexing="ij")
    n = np.stack([np.cos(U) * np.cos(W), np.sin(U) * np.cos(W), np.sin(W)], -1); dA = rt * (RT + rt * np.cos(W)); dA = dA / dA.sum()
    dirs = [d for d in product((0, 1), repeat=3) if any(d)]
    ic = 2 * (np.abs(n).sum(-1) * dA).sum(); it = 2 * (sum(np.abs(n @ np.array(d)) for d in dirs) * dA).sum()
    print("limites toro: cubos %.4f tetra %.4f" % (ic, it), "esfera: 3 e %.4f" % (3 + 3 * 2**.5 + 3**.5))
    esfera = lambda x: 1 - np.linalg.norm(x, axis=-1)
    for nome, f, A0, n0 in (("esfera", esfera, 4 * np.pi, (1, 1, 1)), ("toro", toro, 4 * np.pi**2 * RT * rt, (1, 1, .5))):
        for N in (16, 32, 64):
            h = 3.2 / N; a = -1.6 * np.array(n0) + [.003, .007, .011]; Z = amostra(f, a, h, tuple(int(N * k) + 1 for k in n0))
            r = [len(m(Z, 0)[1]) * h * h / A0 for m in (marching_cubes, marching_tetraedros)]
            print(nome, N, "cubos %.3f tetra %.3f razao %.2f" % (*r, r[1] / r[0]))


# ---------------------------------------------------------------- figura 5 e tabela: o joelho
def joelho(k):
    d = np.load(codigos / "dados/joelho.npz"); f, h = d["f"].astype(float), d["h"]
    n = [m // k for m in f.shape]
    return f[:n[0]*k, :n[1]*k, :n[2]*k].reshape(n[0], k, n[1], k, n[2], k).mean((1, 3, 5)), h * k


def fig_joelho():
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.95), layout="constrained", width_ratios=(1, 1, 1.35))
    for k in (4, 2, 1):
        f, h = joelho(k)
        cel, vis = celulas_ativas(piramide(f), 300)
        P, T = marching_cubes(f, 300, cel); P = P * h
        N = np.prod(np.array(f.shape) - 1)
        chi, bordo, A, V = medidas_malha(P, T)
        print("joelho k=%d celulas %d ativas %d visitas %d (%.1f%%) T %d chi %d area %.1f cm2" % (k, N, len(cel), vis, 100 * vis / N, len(T), chi, A / 100))
        if k == 1:
            hist, b = np.histogram(f, 120, (-1050, 1600))
            ax[2].fill_between((b[1:] + b[:-1]) / 2, hist / hist.sum(), color=cores[0], lw=0, alpha=.85)
        if k == 2:
            alvo = P.mean(0); cam = Camera(alvo + np.array([-190, -330, 60]), alvo, abertura=26, tam=(300, 380))
            ax[1].imshow(desenha(cam, P, T, (.88, .86, .80)))
            cel = celulas_ativas(piramide(f), -300)[0]; Q, R = marching_cubes(f, -300, cel)
            ax[0].imshow(desenha(cam, Q * h, R, (.86, .74, .66)))
    limpa(ax[0], "$-300$ HU"); limpa(ax[1], "300 HU")
    ax[2].set_yscale("log"); ax[2].set(xlabel="valor (HU)", title="fração dos voxels", xlim=(-1050, 1600))
    ax[2].set_xticks([-1000, 0, 1000], ["$-1000$", "0", "1000"])
    for c in (-300, 300):
        ax[2].axvline(c, color=cores[1], lw=.9, ls="--")
    salva(fig, "iso_joelho")


if __name__ == "__main__":
    for nome in sys.argv[1:] or ["fig_celulas", "fig_topologia", "fig_fronteira", "fig_casos", "tab_toro", "tab_contagem", "fig_joelho"]:
        print("--", nome); globals()[nome]()
