"""Generates the figures and the numbers in the tables of Chapter 4."""
from figures_base import *
from cielab import srgb
from draw3d import Camera, render, normals
from project import project

RT, rt = 1., .42


def torus(n, m):
    u, v = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.arange(m) * 2 * np.pi / m, indexing="ij")
    P = np.stack([(RT + rt * np.cos(v)) * np.cos(u), (RT + rt * np.cos(v)) * np.sin(u), rt * np.sin(v)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij"); k = lambda a, b: ((a % n) * m + b % m).ravel()
    q = [k(i, j), k(i + 1, j), k(i + 1, j + 1), k(i, j + 1)]
    return P, np.r_[np.stack(q[:3], 1), np.stack([q[0], q[2], q[3]], 1)]


def fig_perspective():
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained")
    y = np.arange(0, 11.)
    seg = [np.array([[-1, a, 0], [1, a, 0]]) for a in y] + [np.array([[s, 0, 0], [s, 10, 0]]) for s in (-1., 1.)]
    eye = np.array([.8, -3, 2.2]); target = np.array([0, 4, 0.])
    w = (eye - target) / np.linalg.norm(eye - target); u = np.cross((0, 0, 1), w); u /= np.linalg.norm(u); v = np.cross(w, u)
    for s in seg:
        ax[0].plot(s @ u, s @ v, color=colors[0], lw=1); q, _ = project(s, eye, target); ax[1].plot(*q.T, color=colors[0], lw=1)
    q, _ = project(np.array([[1., 1e5, 0], [-1, 1e5, 0], [-1, 10, 0], [1, 10, 0]]), eye, target)
    ax[1].plot(*q[[2, 1]].T, color="0.6", lw=.7, ls=":"); ax[1].plot(*q[[3, 0]].T, color="0.6", lw=.7, ls=":"); ax[1].plot(*q[0], "o", ms=4, color=colors[1])
    for a, t in zip(ax, ("orthographic", "perspective")): a.set_aspect("equal"); bare(a, t)
    t = np.linspace(0, 1, 200)
    for r in (1, 2, 4, 16):
        s = t / ((1 - t) * r + t); ax[2].plot(t, s, color=colors[0], lw=1, alpha=.4 + .15 * np.log2(r)); ax[2].text(.62, .62 / (.38 * r + .62) + .02, str(r), fontsize=7, ha="right")
    ax[2].set(xlabel="fraction $q$ on screen", title="fraction $s$ in space", xticks=[0, 1], yticks=[0, 1])
    save(fig, "scn_perspective")


def fig_pie():
    f = np.array([.25, .15, .1, .25, .15, .1]); b = 2 * np.pi * (np.r_[0, f.cumsum()] - .125)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.5), layout="constrained")
    for a, g in zip(ax, (0, 45, 65)):
        c = np.cos(np.radians(g)); ang = np.unwrap(np.arctan2(c * np.sin(b), np.cos(b)))
        print(g, "degrees; apparent fraction of the angle", (np.diff(ang) / 2 / np.pi).round(3))
        for i in range(6):
            t = np.linspace(b[i], b[i + 1], 60); a.fill(np.r_[0, np.cos(t)], c * np.r_[0, np.sin(t)], color=[colors[0], "0.8", "0.6"][i % 3], ec="w", lw=1)
        a.set(aspect="equal", ylim=(-1.05, 1.05)); bare(a, f"tilt of ${g}^\\circ$")
    save(fig, "scn_pie")


def fig_silhouette():
    P, T = torus(160, 80); w = np.array([0, -np.sin(np.radians(62)), np.cos(np.radians(62))])
    cam = Camera(6 * w, (0, 0, 0), fov=0, height=2.6, size=(420, 330))
    u = np.linspace(0, 2 * np.pi, 500); U, V = np.meshgrid(u, u)
    N = np.stack([np.cos(V) * np.cos(U), np.cos(V) * np.sin(U), np.sin(V)], -1)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.6), layout="constrained", width_ratios=(1.27, 1.27, 1))
    ax[0].imshow(render(cam, P, T, ks=.1)); bare(ax[0], "the surface")
    for c in ax[2].contour(U / np.pi, V / np.pi, N @ w, [0], colors=colors[1], linewidths=1.2).allsegs[0]:
        a, b = c.T * np.pi; X = np.stack([(RT + rt * np.cos(b)) * np.cos(a), (RT + rt * np.cos(b)) * np.sin(a), rt * np.sin(b)], -1)
        q, _ = cam.project(X); ax[1].plot(*q.T, color=colors[1], lw=1.2)
    ax[1].set(xlim=(0, 420), ylim=(330, 0), aspect="equal"); bare(ax[1], "the image of the contour")
    ax[2].set(xlabel="$u/\\pi$", ylabel="$v/\\pi$", title="the contour", xticks=[0, 1, 2], yticks=[0, 1, 2], aspect="equal")
    save(fig, "scn_silhouette")


def fig_lighting():
    w = np.array([0, -.75, .8]); cam = Camera(6 * w, (0, 0, 0), fov=0, height=2.5, size=(300, 240))
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.25), layout="constrained")
    for a, (n, m), N, k, t in zip(ax, ((24, 12), (24, 12), (24, 12), (160, 80)), (False, None, None, None), (0, 0, .5, .5), ("face", "vertex", "with highlight", "fine mesh")):
        P, T = torus(n, m); a.imshow(render(cam, P, T, N=N, ks=k, shininess=60)); bare(a, t)
    save(fig, "scn_lighting")


def fig_shading():
    n = 260; y, x = np.mgrid[1:-1:n * 1j, -1:1:n * 1j]; r2 = x**2 + y**2; inside = r2 < 1
    z = np.sqrt(np.clip(1 - r2, 0, 1)); light = np.array([-.5, .6, .62]); light /= np.linalg.norm(light)
    I = .15 + .85 * np.clip(x * light[0] + y * light[1] + z * light[2], 0, 1)
    f = .5 + .5 * np.sin(5 * x) * np.cos(4 * y)
    decode = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055)**2.4); encode = lambda l: np.where(l <= .0031308, 12.92 * l, 1.055 * l**(1 / 2.4) - .055)
    h = np.radians(250 - 210 * f); mat = srgb(np.stack([np.full_like(f, 72), 38 * np.cos(h), 38 * np.sin(h)], -1))
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.4), layout="constrained")
    cz = np.repeat(encode(.03 + .9 * f)[..., None], 3, -1)
    for a, c, i, t in zip(ax, (cz, cz, plt.get_cmap("viridis")(f)[..., :3], mat), (1, I, I, I), ("gray, no light", "gray", "viridis", "hue only")):
        img = encode(decode(c) * (np.ones_like(I) * i)[..., None]); img[~inside] = 1; a.imshow(img); bare(a, t)
    save(fig, "scn_shading")


def fig_transparency():
    g = np.random.default_rng(2); n = 2500
    A, B = g.normal(0, 1, (n, 2)), g.normal(0, 1, (n, 2)); X = np.r_[A, B]; c = np.array([colors[0]] * n + [colors[1]] * n)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.65), layout="constrained")
    for a, o, t in zip(ax, (np.arange(2 * n), np.r_[n:2 * n, :n], g.permutation(2 * n)), ("blue first", "orange first", "random order")):
        a.scatter(*X[o].T, c=c[o], s=9, alpha=.3, lw=0, rasterized=True); a.set(aspect="equal", xlim=(-3, 3), ylim=(-3, 3)); bare(a, t)
    save(fig, "scn_transparency")


def tab_depth():
    for n, F in ((.001, 1000), (.1, 1000), (1, 1000), (1, 100)):
        m = 2**24 - 1; print(n, F, [f"{z}: {z * z * (1 / n - 1 / F) / m:.2g}" for z in (n, 10, F)])


def tab_coverage():
    """Largest and mean error of the coverage of a pixel by a half-plane."""
    g = np.random.default_rng(0); N = 20000
    t = g.random(N) * 2 * np.pi; d = np.stack([np.cos(t), np.sin(t)], 1); p = g.random((N, 2)); c = (d * p).sum(1)
    def average(k):
        a = (np.arange(k) + .5) / k; q = np.stack(np.meshgrid(a, a), -1).reshape(-1, 2); return ((q @ d.T) < c).mean(0)
    # exact area: integral of the distribution of the sum of two uniforms
    s = np.sort(abs(d), 1); b = c - np.minimum(d, 0).sum(1); m1, m2 = s.T; m1 = np.maximum(m1, 1e-9); f = lambda x: np.maximum(x, 0)**2
    ex = (f(b) - f(b - m1) - f(b - m2) + f(b - m1 - m2)) / (2 * m1 * m2)
    for k in (1, 2, 4, 8, 16):
        e = abs(average(k) - ex); mc = abs((np.einsum("nsi,ni->ns", g.random((4000, k * k, 2)), d[:4000]) < c[:4000, None]).mean(1) - ex[:4000])
        print(k, f"largest {e.max():.3f} bound {(2 * k - 1) / 2 / k**2:.3f} rms {np.sqrt((e**2).mean()):.4f} random rms {np.sqrt((mc**2).mean()):.4f}")
    for m in (255,):
        print("largest count", max(N for N in range(1, 400) if (N / (N + 1))**N / (N + 1) >= 1 / m))


if __name__ == "__main__":
    main(globals(), [fig_perspective, fig_pie, fig_silhouette, fig_lighting, fig_shading, fig_transparency, tab_depth, tab_coverage])
