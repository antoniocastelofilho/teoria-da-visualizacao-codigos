"""Generates the figures and the numbers in the tables of Chapter 3."""
from figures_base import *
from cielab import cielab, deuteranopia, srgb
from palette import palette
from uniformize import uniformize
from scipy.optimize import nnls
from scipy.spatial import ConvexHull

T = np.linspace(0, 1, 256)
rainbow = lambda t: np.stack([np.clip(1.5 - abs(4 * t - c), 0, 1) for c in (3, 2, 1)], -1)
cmap_table = lambda name: plt.get_cmap(name)(T)[:, :3]
gray = uniformize(np.stack([np.linspace(0, 1, 4000)] * 3, 1))
rainbow_uniform = uniformize(rainbow(np.linspace(0, 1, 4000)))


def cie(l):
    """Approximation of the 1931 curves (Wyman, Sloan and Shirley, 2013)."""
    g = lambda a, m, s1, s2: a * np.exp(-.5 * ((l - m) / np.where(l < m, s1, s2))**2)
    return np.stack([g(1.056, 599.8, 37.9, 31) + g(.362, 442, 16, 26.7) + g(-.065, 501.1, 20.4, 26.2),
                     g(.821, 568.8, 46.9, 40.5) + g(.286, 530.9, 16.3, 31.1),
                     g(1.217, 437, 11.8, 36) + g(.681, 459, 26, 13.8)])


def fig_metamers():
    l = np.arange(390, 721, 1.)
    A = cie(l)
    s1 = np.ones_like(l)
    target = A @ s1
    peaks = np.stack([np.exp(-.5 * ((l - m) / 9)**2) for m in (450, 540, 610)], 1)
    p, residual = nnls(A @ peaks, target)
    s2 = peaks @ p
    print("weights", p.round(2), "residual", residual, "responses", (A @ s1).round(2), (A @ s2).round(2))
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 1.7), layout="constrained")
    for c, color, n in zip(A, (colors[1], colors[2], colors[0]), ("$a_1$", "$a_2$", "$a_3$")):
        ax[0].plot(l, c, color=color); ax[0].text(l[c.argmax()], c.max() + .06, n, color=color, ha="center")
    ax[1].plot(l, s1, color=colors[0]); ax[1].plot(l, s2, color=colors[1])
    ax[0].set_title("response curves"); ax[1].set_title("two spectra, the same color")
    for a in ax:
        a.set_xlabel("wavelength (nm)"); a.set_xlim(390, 720)
    ax[0].set_ylim(0, 2.1); ax[1].set_ylim(0, 3.8)
    save(fig, "col_metamers")


def fig_scales():
    fig, ax = plt.subplots(2, 4, figsize=(WIDTH, 1.85), layout="constrained", height_ratios=[1, 4], sharex=True)
    for a, c, t in zip(ax.T, (rainbow(T), rainbow_uniform, cmap_table("viridis"), gray), ("rainbow", "uniform rainbow", "viridis", "gray")):
        a[0].imshow(c[None], aspect="auto", extent=(0, 1, 0, 1)); a[0].set_yticks([]); a[0].set_title(t); a[0].tick_params(bottom=False)
        L = cielab(c); v = np.linalg.norm(np.diff(L, axis=0), axis=1) * 255
        a[1].plot(T, L[:, 0], color="0.2", lw=1.2); a[1].plot(T[1:], v / 10, color=colors[1], lw=.9)
        a[1].set_ylim(0, 105); a[1].set_xticks([0, 1]); a[1].set_yticks([0, 50, 100] if a is ax[0] or a[0] is ax[0, 0] else [])
    ax[1, 0].set_ylabel("$L^*$ and $v/10$")
    save(fig, "col_scales")


def tab_scales():
    for name, c in (("rainbow", rainbow(T)), ("uniform rainbow", rainbow_uniform), ("viridis", cmap_table("viridis")), ("cividis", cmap_table("cividis")), ("RdBu", cmap_table("RdBu")), ("gray", gray)):
        L = cielab(c); D = np.diff(L, axis=0); v = np.linalg.norm(D, axis=1)
        inv = np.count_nonzero(np.diff(np.sign(D[:, 0][abs(D[:, 0]) > 1e-3])))
        def confused(C):
            """largest distance on the scale between two colors less than 5 units apart"""
            d = np.linalg.norm(C[:, None] - C, axis=-1); i, j = np.nonzero(d < 5); return abs(i - j).max() / 255
        print(f"{name:14s} S {v.sum():.0f} ratio {v.max() / v.min():.1f} inversions {inv} L* {L[0, 0]:.0f} {L[-1, 0]:.0f}"
              f" confuses {confused(L):.2f} deut {confused(cielab(deuteranopia(c))):.2f} gray {confused(L[:, :1]):.2f}")


def fig_edges():
    n = 260
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    f = np.hypot(x, y) / np.sqrt(2)
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.45), layout="constrained")
    for a, c, t in zip(ax, (rainbow(T), cmap_table("viridis")), ("rainbow", "viridis")):
        a.imshow(np.stack([np.interp(f, T, k) for k in c.T], -1), origin="lower"); bare(a, t)
    for a, c in zip(ax[2:], (rainbow(T), cmap_table("viridis"))):
        L = cielab(np.stack([np.interp(f, T, k) for k in c.T], -1))
        g = np.sqrt(sum((np.gradient(L[..., k], 1 / n)[e])**2 for k in range(3) for e in (0, 1)))
        a.imshow(g, origin="lower", cmap="gray_r", vmin=0, vmax=900); bare(a, "variation of the color")
    save(fig, "col_edges")


def candidates():
    g = np.linspace(0, 1, 33)
    s = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    L = cielab(s); k = (L[:, 0] >= 35) & (L[:, 0] <= 80)
    return s[k], L[k]


def fig_palettes():
    s, L = candidates()
    D = cielab(deuteranopia(s))
    start = np.linalg.norm(L - cielab(np.array([0, .447, .698])), axis=1).argmin()
    g = np.linspace(0, 1, 33); cube = cielab(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1))
    print("candidates", len(s), "volume (convex hull, bound)", ConvexHull(L).volume)
    smallest = lambda C: min(np.linalg.norm(C[i] - C[j]) for i in range(len(C)) for j in range(i))
    # joint distance: the smaller of the two visions
    def joint(n):
        e = [start]; d = np.full(len(s), np.inf)
        while len(e) < n:
            k = e[-1]; d = np.minimum(d, np.minimum(np.linalg.norm(L - L[k], axis=1), np.linalg.norm(D - D[k], axis=1))); e.append(int(d.argmax()))
        return e
    for n in (4, 6, 8, 10, 15, 20):
        e, m = palette(L, n, start); c = joint(n)
        print(n, f"normal {m:.0f} (deut {smallest(D[e]):.0f})  joint {smallest(L[c]):.0f} (deut {smallest(D[c]):.0f})")
    t10 = np.array(plt.get_cmap("tab10").colors); print("tab10", smallest(cielab(t10)).round(), smallest(cielab(deuteranopia(t10))).round())
    e, _ = palette(L, 8, start); c = joint(8)
    fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 1.35), layout="constrained")
    for j, (q, t) in enumerate(((s[e], "common vision only"), (s[c], "both visions"))):
        for i, (r, n) in enumerate(((q, "common"), (deuteranopia(q), "no M cones"))):
            ax[i, j].imshow(r[None], aspect="auto"); bare(ax[i, j]); ax[i, j].spines[:].set_visible(False)
            if j == 0: ax[i, j].set_ylabel(n, rotation=0, ha="right", va="center")
        ax[0, j].set_title(t)
    save(fig, "col_palettes")


def tab_gamma():
    light = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055)**2.4)
    for k in (10, 26, 50, 128, 254):
        a, b = light(np.array([k, k + 1]) / 255); print("level", k, f"light {a:.4f} relative step {b / a - 1:.3f}; linear 8 bits there {1 / 255 / a:.3f}")
    print("L* of gray 128", cielab(np.full(3, 128 / 255))[0].round(1), "188", light(np.array(188 / 255)).round(3))
    v, g = np.array([.85, .15, .15]), np.array([.35, .48, .10])
    print("red/green", np.linalg.norm(cielab(v) - cielab(g)), np.linalg.norm(cielab(deuteranopia(v)) - cielab(deuteranopia(g))))


def fig_context():
    """Two equal squares and the Mach bands, with the response of the model."""
    n = 400
    background = np.tile(np.linspace(.12, .88, n), (n // 2, 1))
    for a in (50, 270): background[60:140, a:a + 80] = .5
    x = np.linspace(-6, 6, 1201); I = np.clip((x + 3) / 6, 0, 1)
    u = np.arange(-5, 5.01, .01); k = np.exp(-u**2 / 2); k /= k.sum()
    R = I - np.convolve(np.pad(I, len(k) // 2, mode="edge"), k, mode="valid")
    print("peak", R.max(), "predicted", 1 / 6 / np.sqrt(2 * np.pi))
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.45), layout="constrained")
    ax[0].imshow(background, cmap="gray", vmin=0, vmax=1); bare(ax[0], "two equal squares")
    ax[1].imshow(np.tile(.2 + .6 * I, (600, 1)), cmap="gray", vmin=0, vmax=1); bare(ax[1], "two bands that do not exist")
    ax[2].plot(x, I, color="0.2"); ax[2].plot(x, 5 * R, color=colors[1]); ax[2].set_xlabel("$x/\\sigma$"); ax[2].set_title("$I$ and $5R$")
    save(fig, "col_context")


def fig_normalize():
    """Two relevance maps, with their own scale and with a common scale."""
    from scipy.ndimage import gaussian_filter
    y, x = np.mgrid[0:1:80j, 0:1:80j]
    g = np.random.default_rng(4)
    r = [gaussian_filter(g.standard_normal((80, 80)), 6) for _ in range(2)]; r = [q / q.std() for q in r]
    a = np.exp(-((x - .4)**2 + (y - .55)**2) / .02) + .02 * r[0]
    b = .02 * r[1]
    print("amplitudes", np.ptp(a), np.ptp(b))
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.45), layout="constrained")
    for e, c, t, lim in zip(ax, (a, b, a, b), ("A, own scale", "B, own scale", "A, common scale", "B, common scale"), (None, None, 1, 1)):
        e.imshow(c, cmap="viridis", **({} if lim is None else dict(vmin=min(a.min(), b.min()), vmax=a.max()))); bare(e, t)
    save(fig, "col_normalize")


def tab_cones():
    """Responses of the L and M cones along the scales (Hunt, Pointer and Estevez matrix)."""
    H = np.array([[.4002, .7076, -.0808], [-.2263, 1.1653, .0457], [0, 0, .9182]])
    import cielab as m
    light = lambda s: np.where(s <= .04045, s / 12.92, ((s + .055) / 1.055)**2.4)
    for n in ("rainbow", "viridis", "cividis", "magma"):
        c = rainbow(T) if n == "rainbow" else cmap_table(n)
        q = light(c) @ m.M.T @ H.T
        print(n, "smallest variation of L, M, S:", np.diff(q, axis=0).min(0).round(5), "drops", (np.diff(q, axis=0) < 0).sum(0))
    p = np.linalg.solve(m.M, cie(np.array([500.]))[:, 0]); print("500 nm in the screen primaries", p.round(2))


if __name__ == "__main__":
    main(globals(), [fig_metamers, fig_scales, tab_scales, fig_edges, fig_palettes, tab_gamma, fig_context, fig_normalize, tab_cones])
