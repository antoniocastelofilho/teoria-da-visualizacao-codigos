"""Generates the figures and the numbers in the tables of Chapter 6."""
from figures_base import *
from splat import splat
from ray_gradient import ray_gradient
from integrate import integrate
from preintegrate import preintegrate

data = load("knee")


def tent(c, w, h): return lambda f: h * np.clip(1 - np.abs(f - c) / w, 0, 1)


def fig_ray():
    n = 1200; s = (np.arange(n) + .5) / n * 10; g = lambda a, b: 1 / (1 + np.exp(-(s - a) / .06)) - 1 / (1 + np.exp(-(s - b) / .06))
    tau = .12 * g(1, 9) + 2.2 * g(2.5, 3.6) + 2.2 * g(6.5, 7.6); color = .35 + .6 * (g(2.5, 3.6) + g(6.5, 7.6))
    L, dc, dt = ray_gradient(tau, color, 10 / n); T = np.exp(-np.r_[0, np.cumsum(tau)[:-1]] * 10 / n)
    print("L", L, "weights up to 3.6", dc[s < 3.6].sum(), "second", dc[(s > 6.5) & (s < 7.6)].sum())
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.55), layout="constrained")
    ax[0].plot(s, tau, color="0.2"); ax[0].set_title("extinction $\\tau$")
    ax[1].plot(s, T, color=colors[0]); ax[1].plot(s, T * tau / 2, color=colors[1]); ax[1].set_title("$T$ and weight $\\tau T/2$")
    ax[2].plot(s, dt / (10 / n), color=colors[2]); ax[2].axhline(0, color="0.6", lw=.6); ax[2].set_title("derivative in $\\tau(s)$")
    for a in ax: a.set_xlabel("$s$")
    save(fig, "vol_ray")


def volume():
    k = [k for k in data if data[k].ndim == 3][0]; f = data[k].astype(float); return np.moveaxis(f, 0, -1) if f.shape[0] < 0 else f


def view(f): return np.flip(f.T, 0)


def fig_modes():
    f = volume(); print(f.shape)
    f = np.moveaxis(f, 1, -1)                     # the ray follows the second axis
    G = np.stack(np.gradient(f)); m = np.sqrt((G**2).sum(0)); light = np.array([-.45, .45, -.77])
    diff = np.clip(-(G * light[:, None, None, None]).sum(0) / np.maximum(m, 1), 0, 1)
    skin = tent(-250, 250, .05); tau = skin(f) + np.clip((f - 180) / 250, 0, 1) * .6
    color = (.35 + .55 * diff) * np.where(f > 150, 1.15, .75)
    L, A = integrate(tau, np.clip(color, 0, 1), 1.); img = L + (1 - A)
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.9), layout="constrained")
    ok = f > 250; i = ok.argmax(-1)[..., None]; pr = np.where(ok.any(-1), np.take_along_axis(np.clip(.25 + .75 * diff, 0, 1), i, -1)[..., 0], 1)
    for a, q, t in zip(ax, (-f.mean(-1), -f.max(-1), img, pr), ("mean", "maximum", "emission and absorption", "first hit")):
        a.imshow(view(q), cmap="gray"); bare(a, t)
    save(fig, "vol_modes")


def fig_preint():
    n = 220; x, y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n)); r2 = x**2 + y**2
    field = lambda z: 1 - np.sqrt(r2[..., None] + z**2)
    tau, color = tent(.45, .03, 25.), lambda f: np.clip(.05 + .9 * f, 0, 1)
    def sample(p): z = -1 + p * (np.arange(int(round(2 / p))) + .5); f = field(z); return integrate(tau(f), color(f), p)
    def pre(p):
        v = np.linspace(-.5, 1, 256); L, A = preintegrate(tau, color, v, p); z = -1 + p * np.arange(int(round(2 / p)) + 1)
        k = np.clip(np.rint((field(z) + .5) / 1.5 * 255), 0, 255).astype(int); l, a = L[k[..., :-1], k[..., 1:]], A[k[..., :-1], k[..., 1:]]
        S, O = np.zeros(r2.shape), np.zeros(r2.shape)
        for j in range(l.shape[-1]): S += (1 - O) * l[..., j]; O += (1 - O) * a[..., j]
        return S, O
    ref = sample(.0025); p = .1; im = [sample(p), pre(p), ref]
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.65), layout="constrained")
    for a, (L, A), t in zip(ax, im, ("step $0.1$", "step $0.1$, preintegrated", "step $0.0025$")):
        img = 1 - A + L; print(t, "rms error", np.sqrt(((img - (1 - ref[1] + ref[0]))**2).mean())); a.imshow(img, cmap="gray", vmin=0, vmax=1); bare(a, t)
    save(fig, "vol_preint")


def fig_arcs():
    g = np.random.default_rng(1); n = 110; e = np.linspace(-1, 1, n); r = np.sqrt(sum(q**2 for q in np.meshgrid(e, e, e, indexing="ij")))
    w = .035; S = lambda u: 1 / (1 + np.exp(np.clip(-u, -50, 50)))
    f = 100 * S((.8 - r) / w) + 200 * S((.42 - r) / w) + g.normal(0, 1.5, r.shape)
    G = np.sqrt(sum(q**2 for q in np.gradient(f, e[1] - e[0])))[4:-4, 4:-4, 4:-4]; f = f[4:-4, 4:-4, 4:-4]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 1.9), layout="constrained")
    t = np.linspace(0, 1, 400); ax[0].plot(t, 100 * S((.8 - t) / w) + 200 * S((.42 - t) / w), color=colors[0]); ax[0].set(xlabel="distance to the center", title="profile of the field")
    H, a, b = np.histogram2d(f.ravel(), G.ravel(), (150, 90), ((-10, 310), (0, 1700))); ax[1].imshow(np.log1p(H.T), origin="lower", aspect="auto", extent=(-10, 310, 0, 1700), cmap="gray_r")
    for lo, hi in ((0, 100), (100, 300)): v = np.linspace(lo, hi, 100); ax[1].plot(v, (v - lo) * (hi - v) / w / (hi - lo), color=colors[1], lw=1)
    ax[1].set(xlabel="value", title="value and gradient", yticks=[0, 800, 1600]); save(fig, "vol_arcs")


def tab_order():
    D = 4.; f = lambda s: .5 + .4 * np.sin(2.3 * s)
    cases = {"smooth": (lambda v: 1.5 * v**2, lambda v: .2 + .7 * v), "tent": (tent(.6, .05, 20.), lambda v: .2 + .7 * v)}
    for name, (tau, color) in cases.items():
        def L(s, p): return integrate(tau(f(s))[None], color(f(s))[None], p)[0][0]
        m = 400000; ref = L((np.arange(m) + .5) * D / m, D / m) if m < 1 else None
        s = (np.arange(m) + .5) * D / m; q = tau(f(s)) * D / m; T = np.exp(-np.r_[0, np.cumsum(q)[:-1]]); ref = (T * (1 - np.exp(-q)) * color(f(s))).sum()
        for n in (20, 40, 80, 160, 320):
            p = D / n; k = np.arange(n); e1 = L(k * p, p) - ref; e2 = L((k + .5) * p, p) - ref
            a, b = f(k * p), f((k + 1) * p); sub = 400; w = (np.arange(sub) + .5) / sub
            v = ((1 - w) * a[:, None] + w * b[:, None]).ravel(); e3 = integrate(tau(v)[None], color(v)[None], p / sub)[0][0] - ref
            print(name, n, f"{abs(e1):.1e} {abs(e2):.1e} {abs(e3):.1e}")


def tab_limit():
    c = lambda s: .3 + .5 * np.sin(s)
    for K in (1, 10, 100, 1000):
        n = 2000000; s = (np.arange(n) + .5) * 2 / n; w = K * np.exp(-K * s) * 2 / n; print(K, "color", abs((w * c(s)).sum() - c(0)), "depth", (w * s).sum(), "transp", np.exp(-2 * K))


def tab_empty():
    f = volume()
    for name, (lo, hi) in dict(skin=(-600, -200), osso=(250, 3000), tent=(80, 160)).items():
        r = []
        for b in (4, 8, 16):
            n = [(k - 1) // b for k in f.shape]; mn = mx = None
            q = f[:n[0] * b + 1, :n[1] * b + 1, :n[2] * b + 1]
            v = np.lib.stride_tricks.sliding_window_view(q, (b + 1,) * 3)[::b, ::b, ::b]; mn, mx = v.min((3, 4, 5)), v.max((3, 4, 5))
            r.append(((mx <= lo) | (mn >= hi)).mean())
        print(name, np.round(r, 3))


def fig_splats():
    g = np.random.default_rng(0); n = 1100; u, v = g.uniform(0, 2 * np.pi, (2, 4 * n)); k = g.random(4 * n) < (1 + .4 * np.cos(v)) / 1.4; u, v = u[k][:n], v[k][:n]; n = len(u); e = np.stack([np.cos(u) * np.cos(v), np.sin(u) * np.cos(v), np.sin(v)], -1); p = np.stack([(1 + .4 * np.cos(v)) * np.cos(u), (1 + .4 * np.cos(v)) * np.sin(u), .4 * np.sin(v)], -1); q = np.radians(50); R = np.array([[1, 0, 0], [0, np.cos(q), -np.sin(q)], [0, np.sin(q), np.cos(q)]]); p = p @ R.T + [0, 0, 5]; e = e @ R.T; light = np.array([.4, -.6, -.7]) / np.linalg.norm([.4, -.6, -.7]); N = 220; s = np.linspace(-1.25, 1.25, N); X = np.stack(np.meshgrid(s, s), -1); I = []
    for scl in (.35, 1):
        L, A = np.zeros((N, N)), np.zeros((N, N))
        for i in np.argsort(p[:, 2]): c, S = splat(p[i], scl**2 * (.075**2 * (np.eye(3) - np.outer(e[i], e[i])) + .01**2 * np.outer(e[i], e[i])), 4.5); w = X - c; al = .95 * np.exp(-np.einsum("...i,ij,...j", w, np.linalg.inv(S + 1e-5 * np.eye(2)), w) / 2); L += (1 - A) * al * (.15 + .85 * max(e[i] @ light, 0)); A += (1 - A) * al
        I.append(L + 1 - A)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained", width_ratios=[1, 1, 1.25])
    for a, M, t in zip(ax, I, ("reduced splats", "full splats")): a.imshow(M, cmap="gray", vmin=0, vmax=1); bare(a, t)
    a = ax[2]; z = np.linspace(-8, 8, 8001); D = np.linspace(-3, 3, 121); h = z[1] - z[0]; G = lambda m: 1.2 * np.exp(-(z - m)**2 / 2) / np.sqrt(2 * np.pi); al = 1 - np.exp(-1.2); V = []
    for d in D: t1, t2 = G(-d / 2), G(d / 2); V.append((t1 * np.exp(-np.cumsum(t1 + t2) * h)).sum() * h)
    a.plot(D, V, color=colors[0], label="integral"); a.plot(D, np.where(D > 0, al, al * (1 - al)), color=colors[1], lw=1, label="in order"); a.set_xlabel("distance between the centers"); a.set_ylabel("light of the first one"); a.legend(fontsize=7, loc="upper left"); a.set_ylim(0, 1); print("jump", al**2, "in the middle", V[60], "alpha", al); save(fig, "vol_splats")


if __name__ == "__main__":
    main(globals(), [fig_ray, fig_modes, fig_preint, fig_arcs, tab_order, tab_limit, tab_empty, fig_splats])
