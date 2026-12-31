"""Gera as figuras e os números das tabelas do capítulo 6."""
from figuras_base import *
from mancha import mancha
from gradiente_raio import gradiente_raio
from integra import integra
from preintegra import preintegra

dado = np.load(codigos / "dados" / "joelho.npz")


def tenda(c, w, h): return lambda f: h * np.clip(1 - np.abs(f - c) / w, 0, 1)


def fig_raio():
    n = 1200; s = (np.arange(n) + .5) / n * 10; g = lambda a, b: 1 / (1 + np.exp(-(s - a) / .06)) - 1 / (1 + np.exp(-(s - b) / .06))
    tau = .12 * g(1, 9) + 2.2 * g(2.5, 3.6) + 2.2 * g(6.5, 7.6); cor = .35 + .6 * (g(2.5, 3.6) + g(6.5, 7.6))
    L, dc, dt = gradiente_raio(tau, cor, 10 / n); T = np.exp(-np.r_[0, np.cumsum(tau)[:-1]] * 10 / n)
    print("L", L, "pesos até 3.6", dc[s < 3.6].sum(), "segundo", dc[(s > 6.5) & (s < 7.6)].sum())
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.55), layout="constrained")
    ax[0].plot(s, tau, color="0.2"); ax[0].set_title("extinção $\\tau$")
    ax[1].plot(s, T, color=cores[0]); ax[1].plot(s, T * tau / 2, color=cores[1]); ax[1].set_title("$T$ e peso $\\tau T/2$")
    ax[2].plot(s, dt / (10 / n), color=cores[2]); ax[2].axhline(0, color="0.6", lw=.6); ax[2].set_title("derivada em $\\tau(s)$")
    for a in ax: a.set_xlabel("$s$")
    salva(fig, "vol_raio")


def volume():
    k = [k for k in dado if dado[k].ndim == 3][0]; f = dado[k].astype(float); return np.moveaxis(f, 0, -1) if f.shape[0] < 0 else f


def vista(f): return np.flip(f.T, 0)


def fig_modos():
    f = volume(); print(f.shape)
    f = np.moveaxis(f, 1, -1)                     # o raio segue o segundo eixo
    G = np.stack(np.gradient(f)); m = np.sqrt((G**2).sum(0)); luz = np.array([-.45, .45, -.77])
    dif = np.clip(-(G * luz[:, None, None, None]).sum(0) / np.maximum(m, 1), 0, 1)
    pele = tenda(-250, 250, .05); tau = pele(f) + np.clip((f - 180) / 250, 0, 1) * .6
    cor = (.35 + .55 * dif) * np.where(f > 150, 1.15, .75)
    L, A = integra(tau, np.clip(cor, 0, 1), 1.); img = L + (1 - A)
    fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.9), layout="constrained")
    ok = f > 250; i = ok.argmax(-1)[..., None]; pr = np.where(ok.any(-1), np.take_along_axis(np.clip(.25 + .75 * dif, 0, 1), i, -1)[..., 0], 1)
    for a, q, t in zip(ax, (-f.mean(-1), -f.max(-1), img, pr), ("média", "máximo", "emissão e absorção", "primeiro acerto")):
        a.imshow(vista(q), cmap="gray"); limpa(a, t)
    salva(fig, "vol_modos")


def fig_preint():
    n = 220; x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n)); r2 = x**2 + y**2
    campo = lambda z: 1 - np.sqrt(r2[..., None] + z**2)
    tau, cor = tenda(.45, .03, 25.), lambda f: np.clip(.05 + .9 * f, 0, 1)
    def amostra(p): z = -1 + p * (np.arange(int(round(2 / p))) + .5); f = campo(z); return integra(tau(f), cor(f), p)
    def pre(p):
        v = np.linspace(-.5, 1, 256); L, A = preintegra(tau, cor, v, p); z = -1 + p * np.arange(int(round(2 / p)) + 1)
        k = np.clip(np.rint((campo(z) + .5) / 1.5 * 255), 0, 255).astype(int); l, a = L[k[..., :-1], k[..., 1:]], A[k[..., :-1], k[..., 1:]]
        S, O = np.zeros(r2.shape), np.zeros(r2.shape)
        for j in range(l.shape[-1]): S += (1 - O) * l[..., j]; O += (1 - O) * a[..., j]
        return S, O
    ref = amostra(.0025); p = .1; im = [amostra(p), pre(p), ref]
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.65), layout="constrained")
    for a, (L, A), t in zip(ax, im, ("passo $0{,}1$", "passo $0{,}1$, pré-integrado", "passo $0{,}0025$")):
        img = 1 - A + L; print(t, "erro rms", np.sqrt(((img - (1 - ref[1] + ref[0]))**2).mean())); a.imshow(img, cmap="gray", vmin=0, vmax=1); limpa(a, t)
    salva(fig, "vol_preint")


def fig_arcos():
    g = np.random.default_rng(1); n = 110; e = np.linspace(-1, 1, n); r = np.sqrt(sum(q**2 for q in np.meshgrid(e, e, e, indexing="ij")))
    w = .035; S = lambda u: 1 / (1 + np.exp(np.clip(-u, -50, 50)))
    f = 100 * S((.8 - r) / w) + 200 * S((.42 - r) / w) + g.normal(0, 1.5, r.shape)
    G = np.sqrt(sum(q**2 for q in np.gradient(f, e[1] - e[0])))[4:-4, 4:-4, 4:-4]; f = f[4:-4, 4:-4, 4:-4]
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 1.9), layout="constrained")
    t = np.linspace(0, 1, 400); ax[0].plot(t, 100 * S((.8 - t) / w) + 200 * S((.42 - t) / w), color=cores[0]); ax[0].set(xlabel="distância ao centro", title="perfil do campo")
    H, a, b = np.histogram2d(f.ravel(), G.ravel(), (150, 90), ((-10, 310), (0, 1700))); ax[1].imshow(np.log1p(H.T), origin="lower", aspect="auto", extent=(-10, 310, 0, 1700), cmap="gray_r")
    for lo, hi in ((0, 100), (100, 300)): v = np.linspace(lo, hi, 100); ax[1].plot(v, (v - lo) * (hi - v) / w / (hi - lo), color=cores[1], lw=1)
    ax[1].set(xlabel="valor", title="valor e gradiente", yticks=[0, 800, 1600]); salva(fig, "vol_arcos")


def tab_ordem():
    D = 4.; f = lambda s: .5 + .4 * np.sin(2.3 * s)
    casos = {"suave": (lambda v: 1.5 * v**2, lambda v: .2 + .7 * v), "tenda": (tenda(.6, .05, 20.), lambda v: .2 + .7 * v)}
    for nome, (tau, cor) in casos.items():
        def L(s, p): return integra(tau(f(s))[None], cor(f(s))[None], p)[0][0]
        m = 400000; ref = L((np.arange(m) + .5) * D / m, D / m) if m < 1 else None
        s = (np.arange(m) + .5) * D / m; q = tau(f(s)) * D / m; T = np.exp(-np.r_[0, np.cumsum(q)[:-1]]); ref = (T * (1 - np.exp(-q)) * cor(f(s))).sum()
        for n in (20, 40, 80, 160, 320):
            p = D / n; k = np.arange(n); e1 = L(k * p, p) - ref; e2 = L((k + .5) * p, p) - ref
            a, b = f(k * p), f((k + 1) * p); sub = 400; w = (np.arange(sub) + .5) / sub
            v = ((1 - w) * a[:, None] + w * b[:, None]).ravel(); e3 = integra(tau(v)[None], cor(v)[None], p / sub)[0][0] - ref
            print(nome, n, f"{abs(e1):.1e} {abs(e2):.1e} {abs(e3):.1e}")


def tab_limite():
    c = lambda s: .3 + .5 * np.sin(s)
    for K in (1, 10, 100, 1000):
        n = 2000000; s = (np.arange(n) + .5) * 2 / n; w = K * np.exp(-K * s) * 2 / n; print(K, "cor", abs((w * c(s)).sum() - c(0)), "prof", (w * s).sum(), "transp", np.exp(-2 * K))


def tab_vazio():
    f = volume(); 
    for nome, (lo, hi) in dict(pele=(-600, -200), osso=(250, 3000), tenda=(80, 160)).items():
        r = []
        for b in (4, 8, 16):
            n = [(k - 1) // b for k in f.shape]; mn = mx = None
            q = f[:n[0] * b + 1, :n[1] * b + 1, :n[2] * b + 1]
            v = np.lib.stride_tricks.sliding_window_view(q, (b + 1,) * 3)[::b, ::b, ::b]; mn, mx = v.min((3, 4, 5)), v.max((3, 4, 5))
            r.append(((mx <= lo) | (mn >= hi)).mean())
        print(nome, np.round(r, 3))


def fig_manchas():
    g = np.random.default_rng(0); n = 1100; u, v = g.uniform(0, 2 * np.pi, (2, 4 * n)); k = g.random(4 * n) < (1 + .4 * np.cos(v)) / 1.4; u, v = u[k][:n], v[k][:n]; n = len(u); e = np.stack([np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v)], -1); p = np.stack([(1 + .4 * np.cos(v)) * np.cos(u), (1 + .4 * np.cos(v)) * np.sin(u), .4 * np.sin(v)], -1); q = np.radians(50); R = np.array([[1, 0, 0], [0, np.cos(q), -np.sin(q)], [0, np.sin(q), np.cos(q)]]); p = p @ R.T + [0, 0, 5]; e = e @ R.T; luz = np.array([.4, -.6, -.7]) / np.linalg.norm([.4, -.6, -.7]); N = 220; s = np.linspace(-1.25, 1.25, N); X = np.stack(np.meshgrid(s, s), -1); I = []
    for esc in (.35, 1):
        L, A = np.zeros((N, N)), np.zeros((N, N))
        for i in np.argsort(p[:, 2]): c, S = mancha(p[i], esc**2 * (.075**2 * (np.eye(3) - np.outer(e[i], e[i])) + .01**2 * np.outer(e[i], e[i])), 4.5); w = X - c; al = .95 * np.exp(-np.einsum("...i,ij,...j", w, np.linalg.inv(S + 1e-5 * np.eye(2)), w) / 2); L += (1 - A) * al * (.15 + .85 * max(e[i] @ luz, 0)); A += (1 - A) * al
        I.append(L + 1 - A)
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained", width_ratios=[1, 1, 1.25])
    for a, M, t in zip(ax, I, ("manchas reduzidas", "manchas inteiras")): a.imshow(M, cmap="gray", vmin=0, vmax=1); limpa(a, t)
    a = ax[2]; z = np.linspace(-8, 8, 8001); D = np.linspace(-3, 3, 121); h = z[1] - z[0]; G = lambda m: 1.2 * np.exp(-(z - m)**2 / 2) / np.sqrt(2 * np.pi); al = 1 - np.exp(-1.2); V = []
    for d in D: t1, t2 = G(-d / 2), G(d / 2); V.append((t1 * np.exp(-np.cumsum(t1 + t2) * h)).sum() * h)
    a.plot(D, V, color=cores[0], label="integral"); a.plot(D, np.where(D > 0, al, al * (1 - al)), color=cores[1], lw=1, label="em ordem"); a.set_xlabel("distância entre os centros"); a.set_ylabel("luz da primeira"); a.legend(fontsize=7, loc="upper left"); a.set_ylim(0, 1); print("salto", al**2, "no meio", V[60], "alfa", al); salva(fig, "vol_manchas")


if __name__ == "__main__":
    principal(globals(), [fig_raio, fig_modos, fig_preint, fig_arcos, tab_ordem, tab_limite, tab_vazio, fig_manchas])
