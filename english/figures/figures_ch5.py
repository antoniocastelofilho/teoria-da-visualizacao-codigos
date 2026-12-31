"""Generates the figures and the numbers in the tables of Chapter 5."""
from itertools import permutations, product
from matplotlib.collections import LineCollection
from figures_base import *
from marching_squares import marching_squares
from marching_cubes import TABLE, marching_cubes
from marching_tetrahedra import marching_tetrahedra
from loops import CORNERS, FACES, loops
from active_cells import active_cells, pyramid
from mesh_measures import mesh_measures
from classifier import classifier
from draw3d import Camera, render, unit


def segments(a, S, color, lw=1.2, **k):
    a.add_collection(LineCollection(S, colors=color, linewidths=lw, **k))


def count_curves(S):
    """Number of connected components of a set of segments."""
    parent = {}
    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for s in S.round(9):
        a, b = map(tuple, s)
        parent.setdefault(a, a); parent.setdefault(b, b)
        parent[root(a)] = root(b)
    return len({root(x) for x in parent})


# --------------------------------------------------------------- figure 1: cases and the ambiguous cell
def fig_cells():
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.45), layout="constrained")
    q = np.array([1, -.6, .7, -.8])                     # corners in counterclockwise order
    quad = lambda v: np.array([[v[0], v[3]], [v[1], v[2]]], float)
    e = np.linspace(0, 1, 201); U, V = np.meshgrid(e, e, indexing="ij")
    Z = q[0]*(1-U)*(1-V) + q[1]*U*(1-V) + q[2]*U*V + q[3]*(1-U)*V
    D = q[0] + q[2] - q[1] - q[3]
    print("saddle", (q[0]*q[2] - q[1]*q[3]) / D)
    simple = np.array([1, .5, -.6, -.8])
    panels = [(simple, marching_squares(quad(simple), 0), "unambiguous"),
              (q, marching_squares(quad(q), 0, False), "separates"),
              (q, marching_squares(Z, 0) / 200, "bilinear"),
              (q, marching_squares(quad(q), 0), "with the decider")]
    for a, (v, S, t) in zip(ax, panels):
        a.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], color="0.6", lw=.7)
        segments(a, S, colors[1], 1.6)
        for (x, y), w in zip([(0, 0), (1, 0), (1, 1), (0, 1)], v):
            a.plot(x, y, "o", ms=5.5, mfc=colors[0] if w > 0 else "w", mec=colors[0], clip_on=False)
        a.set(aspect="equal", xlim=(-.1, 1.1), ylim=(-.1, 1.1)); bare(a, t)
    ax[2].plot((q[0] - q[3]) / D, (q[0] - q[1]) / D, "kx", ms=5)
    save(fig, "iso_cells")


# --------------------------------------------------------------- figure 2: the topology and the grid step
def fig_topology():
    f = lambda x, y: np.exp(-((x + .75)**2 + (y + .3)**2) / .5) + np.exp(-((x - .75)**2 + (y - .3)**2) / .5)
    t = np.linspace(-.3, .3, 601)
    print("value at the saddle", f(0, 0))
    c = .55
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.35), layout="constrained")
    fine = np.linspace(0, 1, 401)
    Zf = f(*np.meshgrid(-2 + 4*fine, -1.2 + 2.4*fine, indexing="ij"))
    for a, N in zip(ax, (5, 10, 40)):
        x, y = np.linspace(-2, 2, N + 1), np.linspace(-1.2, 1.2, max(2, round(.6*N)) + 1)
        S = marching_squares(f(*np.meshgrid(x, y, indexing="ij")), c)
        S = S * [x[1] - x[0], y[1] - y[0]] + [-2, -1.2]
        segments(a, marching_squares(Zf, c) * [.01, .006] + [-2, -1.2], "0.6", .8)
        segments(a, S, colors[1], 1.4)
        a.plot(*map(np.ravel, np.meshgrid(x, y)), ".", color="0.35", ms=1.6 if N < 40 else .5)
        a.set(aspect="equal", xlim=(-1.75, 1.75), ylim=(-1.2, 1.2))
        bare(a, f"$h={4/N:.1f}$: {count_curves(S)} curve{'s' if count_curves(S) > 1 else ''}")
        print("N", N, "curves", count_curves(S))
    print("exact", count_curves(marching_squares(Zf, c)))
    save(fig, "iso_topology")


# --------------------------------------------------------------- figure 3: decision boundary
def moons(n, rng, noise=.28):
    t, y = np.pi * rng.random(n), np.arange(n) % 2
    X = np.where(y[:, None] == 0, np.c_[np.cos(t), np.sin(t)], np.c_[1 - np.cos(t), .4 - np.sin(t)])
    return X + noise * rng.normal(size=(n, 2)), y


def fig_boundary():
    rng = np.random.default_rng(7)
    X, y = moons(200, rng)
    a0, b0, n = np.array([-1.7, -1.5]), np.array([2.7, 1.9]), (89, 69)
    h = (b0 - a0) / (np.array(n) - 1)
    G = np.stack(np.meshgrid(*[np.linspace(a0[e], b0[e], n[e]) for e in (0, 1)], indexing="ij"), -1)
    p = classifier(X, y, G.reshape(-1, 2)).reshape(n)
    S0 = marching_squares(p, .5) * h + a0
    B, all_curves = [], []
    for _ in range(200):
        i = rng.integers(200, size=200)
        B.append(classifier(X[i], y[i], G.reshape(-1, 2)).reshape(n))
        all_curves.append(marching_squares(B[-1], .5) * h + a0)
    s = np.std(B, 0)
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.0), layout="constrained")
    for k, m in ((0, "o"), (1, "^")):
        ax[0].plot(*X[y == k].T, m, ms=2.6, mfc="none" if k else colors[0], mec=colors[0] if k == 0 else colors[1], mew=.6)
    segments(ax[0], S0, "k", 1.4)
    for S in all_curves[:40]:
        segments(ax[1], S, "0.55", .35)
    segments(ax[1], S0, "k", 1.4)
    ext = (a0[0], b0[0], a0[1], b0[1])
    for a, t in zip(ax, ("data and boundary", "40 resamples")):
        a.set(aspect="equal", xlim=ext[:2], ylim=ext[2:]); bare(a, t)
    # displacement predicted (std of p / gradient) and measured along the normal
    g = np.stack(np.gradient(p, *h), -1)
    def at(Z, x):                                       # bilinear interpolation
        u = (x - a0) / h; i = np.clip(np.floor(u).astype(int), 0, np.array(n) - 2); r = u - i
        r = r.reshape(r.shape + (1,) * (Z.ndim - 2))
        q = lambda di, dj: Z[i[:, 0] + di, i[:, 1] + dj]
        return (q(0,0)*(1-r[:,0])*(1-r[:,1]) + q(1,0)*r[:,0]*(1-r[:,1]) + q(0,1)*(1-r[:,0])*r[:,1] + q(1,1)*r[:,0]*r[:,1])
    x = S0.mean(1); x = x[(x > a0 + .3).all(1) & (x < b0 - .3).all(1)]
    gr = at(g, x); m = np.linalg.norm(gr, axis=1); nrm = gr / m[:, None]
    pred = at(s, x) / m
    T = np.linspace(-.8, .8, 161); med = []
    for q, w in zip(x, nrm):
        L = q + T[:, None] * w
        L = np.clip(L, a0, b0 - 1e-9)
        d = []
        for Z in B:
            v = at(Z, L) - .5; k = np.flatnonzero(v[:-1] * v[1:] <= 0)
            if len(k):
                r = k + v[k] / (v[k] - v[k+1]); r = T[0] + r * .01
                d.append(r[abs(r).argmin()])
        med.append(np.std(d))
    med = np.array(med)
    print("boundary: gradient min/max %.2f %.2f; predicted min/med/max %.3f %.3f %.3f" % (m.min(), m.max(), pred.min(), np.median(pred), pred.max()))
    print("measured min/med/max %.3f %.3f %.3f correlation %.2f" % (med.min(), np.median(med), med.max(), np.corrcoef(pred, med)[0, 1]))
    for name, w in (("steepest", m.argmax()), ("flattest", m.argmin())):
        print(name, x[w].round(2), "grad %.2f std p %.3f predicted %.3f measured %.3f" % (m[w], at(s, x)[w], pred[w], med[w]))
        ax[1].plot(*x[w], "o", ms=4, mfc="w", mec=colors[1], mew=1.2, zorder=5)
    save(fig, "iso_boundary")
    # logit or probability: same boundary, different grid errors
    def dist(Z, c, k):
        S = marching_squares(Z[::k, ::k], c) * h * k + a0
        return np.abs(classifier(X, y, S.reshape(-1, 2)) - .5).max()
    lg = np.log(np.clip(p, 1e-12, 1) / np.clip(1 - p, 1e-12, 1))
    print("logit x prob, |p-1/2| max:", [(k, round(dist(p, .5, k), 4), round(dist(lg, 0, k), 4)) for k in (1, 2, 4)])


# --------------------------------------------------------------- figure 4: the cases of the cube
def fig_cases():
    rot = [np.eye(3, dtype=int)[list(p)] * np.array(s)[:, None] for p in permutations(range(3)) for s in product((1, -1), repeat=3)]
    rot = [M for M in rot if round(np.linalg.det(M)) == 1]
    seen, rep = set(), []
    for k in sorted(range(256), key=lambda k: bin(k).count("1")):
        if k in seen:
            continue
        rep.append(k)
        for M in rot:
            q = ((CORNERS * 2 - 1) @ M.T + 1) // 2 @ [1, 2, 4]
            d = sum((k >> i & 1) << int(q[i]) for i in range(8)); seen |= {d, 255 - d}
    print("bins", len(rep), "triangles in the table", sum(map(len, TABLE)), "loops", sorted({len(q) for k in range(256) for q in loops(k)}),
          "max loops", max(len(loops(k)) for k in range(256)), "max triangles", max(map(len, TABLE)))
    fig, ax = plt.subplots(3, 5, figsize=(WIDTH, 2.75), layout="constrained")
    cam = Camera((3.0, -1.7, 2.1), (.5, .5, .5), fov=32, size=(170, 170))
    pc, _ = cam.project(CORNERS.astype(float))
    for k, a in zip(rep, ax.ravel()):
        P = np.array([(CORNERS[i] + CORNERS[j]) / 2 for t in TABLE[k] for i, j in t]).reshape(-1, 3)
        T = np.arange(len(P)).reshape(-1, 3)
        a.imshow(render(cam, P, T, (.80, .84, .90), N=False, ks=0, ka=.55, kd=.45) if len(T) else np.ones((170, 170, 3)))
        for i in range(8):
            for e in range(3):
                if not i >> e & 1:
                    a.plot(*pc[[i, i | 1 << e]].T, color="0.45", lw=.5)
            if k >> i & 1:
                a.plot(*pc[i], "o", color=colors[0], ms=3)
        bare(a); a.set_xlabel(str(len(T)), fontsize=8, labelpad=1); a.set(xlim=(15, 155), ylim=(155, 15))
    save(fig, "iso_cases")


# --------------------------------------------------------------- table: order of the error on a torus
RT, rt = 1., .4
def torus(x): return rt**2 - (np.hypot(x[..., 0], x[..., 1]) - RT)**2 - x[..., 2]**2
def torus_distance(x): return np.abs(np.hypot(np.hypot(x[..., 0], x[..., 1]) - RT, x[..., 2]) - rt)
def torus_normal(x):
    q = np.hypot(x[..., 0], x[..., 1]); k = (q - RT) / q
    return unit(np.stack([x[..., 0] * k, x[..., 1] * k, x[..., 2]], -1))


def sample(f, a, h, n):
    X = a + h * np.stack(np.indices(n), -1)
    return f(X)


def tab_torus():
    A0, V0 = 4 * np.pi**2 * RT * rt, 2 * np.pi**2 * RT * rt**2
    for N in (16, 32, 64, 128):
        h = 3.2 / N; a = np.array([-1.6, -1.6, -.8]) + [.003, .007, .011]; n = (N + 1, N + 1, N // 2 + 1)
        f = sample(torus, a, h, n)
        P, T = marching_cubes(f, 0, active_cells(pyramid(f), 0)[0]); u = P; P = a + h * P
        chi, boundary, A, V = mesh_measures(P, T)
        G = np.stack(np.gradient(f, h, edge_order=2), -1)
        i = np.minimum(np.floor(u).astype(int), np.array(n) - 2); r = u - i; g = 0
        for q in np.ndindex(2, 2, 2):
            g = g + np.prod(np.where(q, r, 1 - r), -1)[:, None] * G[tuple((i + q).T)]
        ang = lambda p, q: np.degrees(np.arccos(np.clip((p * q).sum(-1), -1, 1)))
        eg = ang(-unit(g), torus_normal(P)).max()
        F = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); area_f = np.linalg.norm(F, axis=1) / 2
        ef = ang(unit(F), torus_normal(P[T].mean(1)))
        w = np.random.default_rng(0).dirichlet((1, 1, 1), 8)
        d = max(torus_distance(P).max(), torus_distance(np.einsum("kj,tje->kte", w, P[T])).max())
        print("torus N=%d chi=%d boundary=%d dist=%.2e area=%.2e vol=%.2e ang grad=%.3f face max=%.1f face mean(area)=%.2f T=%d Th2/A=%.3f"
              % (N, chi, boundary, d, 1 - A / A0, 1 - V / V0, eg, ef.max(), (ef * area_f).sum() / area_f.sum(), len(T), len(T) * h * h / A0))


def tab_counting():
    # integral of |n1|+|n2|+|n3| on the torus
    t = (np.arange(720) + .5) * np.pi / 360; U, W = np.meshgrid(t, t, indexing="ij")
    n = np.stack([np.cos(U) * np.cos(W), np.sin(U) * np.cos(W), np.sin(W)], -1); dA = rt * (RT + rt * np.cos(W)); dA = dA / dA.sum()
    dirs = [d for d in product((0, 1), repeat=3) if any(d)]
    ic = 2 * (np.abs(n).sum(-1) * dA).sum(); it = 2 * (sum(np.abs(n @ np.array(d)) for d in dirs) * dA).sum()
    print("torus limits: cubes %.4f tetra %.4f" % (ic, it), "sphere: 3 and %.4f" % (3 + 3 * 2**.5 + 3**.5))
    sphere = lambda x: 1 - np.linalg.norm(x, axis=-1)
    for name, f, A0, n0 in (("sphere", sphere, 4 * np.pi, (1, 1, 1)), ("torus", torus, 4 * np.pi**2 * RT * rt, (1, 1, .5))):
        for N in (16, 32, 64):
            h = 3.2 / N; a = -1.6 * np.array(n0) + [.003, .007, .011]; Z = sample(f, a, h, tuple(int(N * k) + 1 for k in n0))
            r = [len(m(Z, 0)[1]) * h * h / A0 for m in (marching_cubes, marching_tetrahedra)]
            print(name, N, "cubes %.3f tetra %.3f ratio %.2f" % (*r, r[1] / r[0]))


# --------------------------------------------------------------- figure 5 and table: the knee
def knee(k):
    d = load("knee"); f, h = d["f"].astype(float), d["h"]
    n = [m // k for m in f.shape]
    return f[:n[0]*k, :n[1]*k, :n[2]*k].reshape(n[0], k, n[1], k, n[2], k).mean((1, 3, 5)), h * k


def fig_knee():
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.95), layout="constrained", width_ratios=(1, 1, 1.35))
    for k in (4, 2, 1):
        f, h = knee(k)
        cells, vis = active_cells(pyramid(f), 300)
        P, T = marching_cubes(f, 300, cells); P = P * h
        N = np.prod(np.array(f.shape) - 1)
        chi, boundary, A, V = mesh_measures(P, T)
        print("knee k=%d cells %d active %d visits %d (%.1f%%) T %d chi %d area %.1f cm2" % (k, N, len(cells), vis, 100 * vis / N, len(T), chi, A / 100))
        if k == 1:
            hist, b = np.histogram(f, 120, (-1050, 1600))
            ax[2].fill_between((b[1:] + b[:-1]) / 2, hist / hist.sum(), color=colors[0], lw=0, alpha=.85)
        if k == 2:
            target = P.mean(0); cam = Camera(target + np.array([-190, -330, 60]), target, fov=26, size=(300, 380))
            ax[1].imshow(render(cam, P, T, (.88, .86, .80)))
            cells = active_cells(pyramid(f), -300)[0]; Q, R = marching_cubes(f, -300, cells)
            ax[0].imshow(render(cam, Q * h, R, (.86, .74, .66)))
    bare(ax[0], "$-300$ HU"); bare(ax[1], "300 HU")
    ax[2].set_yscale("log"); ax[2].set(xlabel="value (HU)", title="fraction of the voxels", xlim=(-1050, 1600))
    ax[2].set_xticks([-1000, 0, 1000], ["$-1000$", "0", "1000"])
    for c in (-300, 300):
        ax[2].axvline(c, color=colors[1], lw=.9, ls="--")
    save(fig, "iso_knee")


if __name__ == "__main__":
    for name in sys.argv[1:] or ["fig_cells", "fig_topology", "fig_boundary", "fig_cases", "tab_torus", "tab_counting", "fig_knee"]:
        print("--", name); globals()[name]()
