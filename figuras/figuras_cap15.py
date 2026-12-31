"""Gera as figuras e os números das tabelas do capítulo 15."""
from figuras_base import *
from pathlib import Path
from classes import classes
from escalas_mapa import escalas_mapa
from moran import acaso_moran, moran
M = np.load(Path(__file__).resolve().parents[1] / "dados" / "mapas.npz")
RAIO = 6371
merc = lambda l, p: (l, np.arctanh(np.sin(p)))
igual = lambda l, p: (l, np.sin(p))
direta = lambda l, p: (l, p)
CENTRO = np.radians([-47.9, -15.8])


def azimutal(l, p):
    l0, p0 = CENTRO; c = np.arccos(np.clip(np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(l - l0), -1, 1)); k = np.where(c < 1e-9, 1, c / np.where(c < 1e-9, 1, np.sin(c))); return k * np.cos(p) * np.sin(l - l0), k * (np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(l - l0))


def estado(i): return M["contornos"][M["inicio"][i]:M["inicio"][i + 1]]


def partes(T):
    k = np.flatnonzero(np.isnan(T[:, 0])); return [T[a:b] for a, b in zip(np.r_[0, k[:-1] + 1], k)]


def area(i):
    a = 0
    for q in partes(estado(i)): x, y = igual(*np.radians(q.astype(float)).T); a += abs((x * np.roll(y, -1) - y * np.roll(x, -1)).sum()) / 2
    return a * RAIO**2


def vizinhos():
    V = [set(map(tuple, estado(i)[~np.isnan(estado(i)[:, 0])])) for i in range(27)]; return np.array([[a != b and bool(V[a] & V[b]) for b in range(27)] for a in range(27)], float)


def pinta(a, cor):
    for i in range(27):
        for q in partes(estado(i)): x, y = igual(*np.radians(q.astype(float)).T); a.fill(x, y / np.cos(np.radians(15))**2 * 1, fc=cor[i], ec="w", lw=.3)
    a.set_aspect("equal"); a.axis("off")


def fig_tissot():
    T = np.radians(M["terra"].astype(float)); fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.95), layout="constrained"); u = np.linspace(0, 2 * np.pi, 40); e = .1
    for a, (n, F) in zip(ax, (("latitude e longitude", direta), ("Mercator", merc), ("áreas iguais", igual))):
        for q in partes(T): q = q[q[:, 1] > -1.35]; a.fill(*F(q[:, 0], np.clip(q[:, 1], -1.35, 1.35)), fc=".85", lw=0) if len(q) > 3 else None
        for l in np.radians(range(-150, 180, 60)):
            for p in np.radians([-60, -30, 0, 30, 60, 72]): h = 1e-5; J = np.c_[np.subtract(F(l + h, p), F(l - h, p)) / (2 * h * np.cos(p)), np.subtract(F(l, p + h), F(l, p - h)) / (2 * h)]; c = np.array(F(l, p)); z = c[:, None] + e * J @ np.array([np.cos(u), np.sin(u)]); a.fill(z[0], z[1], fc=cores[1], alpha=.6, lw=0)
        a.set_aspect("equal"); a.axis("off"); a.set_xlim(-np.pi, np.pi); a.set_title(n)
        for p in (0, 23.5, 60, 72): s = escalas_mapa(F, .1, np.radians(p)); print(n, p, "escalas", s.round(3), "área", s.prod().round(3))
    salva(fig, "map_tissot")


def fig_milnor():
    fig, ax = plt.subplots(1, 2, figsize=(LARG * .9, 2.1), layout="constrained", width_ratios=(1, 1.3)); a = ax[0]
    for q in partes(np.radians(M["terra"].astype(float))):
        q = np.concatenate([np.linspace(q[i], q[i + 1], 12, endpoint=False) for i in range(len(q) - 1)]); z = np.array(azimutal(*q.T)).T; r = np.hypot(*z.T)
        if r.max() < 2.75: a.fill(*z.T, fc=".8", lw=0)
        else: z[r > 2.75] = np.nan; a.plot(*z.T, color=".6", lw=.5)
    u = np.linspace(0, 2 * np.pi, 100)
    for r in (np.pi / 4, np.pi / 2, 3 * np.pi / 4): a.plot(r * np.cos(u), r * np.sin(u), color=cores[0], lw=.6)
    a.plot(0, 0, ".", color=cores[1]); a.set_aspect("equal"); a.axis("off"); a = ax[1]; t = np.linspace(1e-3, 2.4, 200); a.plot(t * RAIO, t / np.sin(t), color=cores[0])
    for n, r in (("Brasil", 2315), ("um hemisfério", 10007)): v = r / RAIO / np.sin(r / RAIO); a.plot(r, v, "o", ms=3, color=cores[1]); a.annotate(n, (r, v), xytext=(-6, 6), ha="right", textcoords="offset points", fontsize=7.5); print(n, r, v.round(5) if hasattr(v, "round") else v)
    a.set_xlabel("raio da região (km)"); a.set_ylabel("menor distorção"); a.set_ylim(.95, 3); salva(fig, "map_milnor")


def densidades(): return M["pop"] / np.array([area(i) for i in range(27)])


def fig_classes():
    A = np.array([area(i) for i in range(27)]); u = list(M["uf"]); print("áreas SP, AM, BR", A[u.index("SP")].round(0), A[u.index("AM")].round(0), A.sum().round(0)); d = densidades(); o = np.argsort(d); print([(u[i], round(float(d[i]), 1)) for i in o]); k = 4; s = np.sort(d); L = {"intervalos iguais": np.linspace(d.min(), d.max(), k + 1)[1:], "mesmo número de estados": s[np.ceil(27 * np.arange(1, k + 1) / k).astype(int) - 1], "classes ótimas": classes(d, k), "ótimas no logaritmo": np.exp(classes(np.log(d), k))}; fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.55), layout="constrained")
    for a, (n, l) in zip(ax, L.items()):
        c = np.minimum(np.searchsorted(l * (1 + 1e-9), d), k - 1); q = lambda v: 1 - sum(((v[c == j] - v[c == j].mean())**2).sum() for j in range(k) if (c == j).any()) / ((v - v.mean())**2).sum(); pinta(a, [plt.cm.Blues(.2 + .27 * j) for j in c]); a.set_title(n, fontsize=8); print(n, l.round(1), np.bincount(c, minlength=k), "explicado", q(d).round(3), "no log", q(np.log(d)).round(3))
    salva(fig, "map_classes")


def fig_funil():
    g = np.random.default_rng(4); n = np.exp(g.normal(np.log(12000), 1.2, 3000)).astype(int) + 800; p = 10e-5; r = g.poisson(n * p) / n * 1e5; o = np.argsort(-r); print("30 maiores taxas: mediana do tamanho", np.median(n[o[:30]]), "geral", np.median(n), "taxa", r[o[:3]].round(0), "zeros", (r == 0).mean().round(3), "tamanho mediano dos zeros", np.median(n[r == 0]))
    m = r.mean() if 0 else (r * n).sum() / n.sum(); tau = 3.; P = np.maximum(g.normal(10, tau, 3000), 0); R = g.poisson(n * P * 1e-5) / n * 1e5; v = 10e5 / n; c = tau**2 / (tau**2 + v); J = 10 + c * (R - 10); print("erro quadrático: bruta", ((R - P)**2).mean().round(1), "ajustada", ((J - P)**2).mean().round(2), "constante", ((10 - P)**2).mean().round(2)); fig, ax = plt.subplots(1, 2, figsize=(LARG, 1.95), layout="constrained", sharey=True)
    t = np.geomspace(800, 1e6, 100)
    for a, z, q in ((ax[0], r, "mesmo risco em todos"), (ax[1], J, "riscos diferentes, taxas ajustadas")): a.semilogx(n, z, ".", ms=1.3, color=cores[0]); a.set_title(q); a.set_xlabel("habitantes"); a.set_ylim(-3, 80)
    ax[0].plot(t, 10 + 2 * np.sqrt(1e6 / t), color=cores[1], lw=.9); ax[0].plot(t, np.maximum(10 - 2 * np.sqrt(1e6 / t), 0), color=cores[1], lw=.9); ax[0].set_ylabel("casos por 100 mil"); salva(fig, "map_funil")


def fig_moran():
    g = np.random.default_rng(0); W = vizinhos(); z = np.log(densidades()); H = np.eye(27) - 1 / 27; w = np.linalg.eigvalsh(H @ W @ H) * 27 / W.sum(); print("pares", W.sum() / 2, "limites do índice", w[[0, -1]].round(3), "esperado", -1 / 26); fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.55), layout="constrained", width_ratios=(1, 1, 1, 1.2)); E = np.linalg.eigh(H @ W @ H)[1]
    for a, (n, v) in zip(ax, (("densidade", z), ("ao acaso", g.permutation(z)), ("menor índice", E[:, 0]))): q = np.argsort(np.argsort(v)) / 26; pinta(a, [plt.cm.Blues(.1 + .85 * t) for t in q]); a.set_title(n); print(n, moran(v, W).round(3))
    R = acaso_moran(z, W, 9999, g); I = moran(z, W); print("p", (1 + (R >= I).sum()) / 10000, "média", R.mean().round(4), "desvio", R.std().round(3)); a = ax[3]; a.hist(R, 40, color="#9ec5e0"); a.axvline(I, color=cores[1]); a.set_yticks([]); a.set_xlabel("índice"); a.set_title("trocas ao acaso"); salva(fig, "map_moran")


def tab_validacao():
    """Colunas suaves e independentes do alvo: não há o que aprender."""
    L = {"ao acaso": [], "por blocos": [], "ruído ao acaso": []}
    for s in range(40):
        g = np.random.default_rng(s); P = g.random((400, 2)); D = ((P[:, None] - P)**2).sum(2); C = np.linalg.cholesky(np.exp(-D / (2 * .1**2)) + 1e-6 * np.eye(400)); X = C @ g.standard_normal((400, 5)); y = C @ g.standard_normal(400); Z = g.standard_normal((400, 5)); b = (P * 4).astype(int) @ [4, 1]
        for n, V, f in (("ao acaso", X, g.integers(0, 10, 400)), ("por blocos", X, g.permutation(16)[b] % 8), ("ruído ao acaso", Z, g.integers(0, 10, 400))):
            q = np.empty(400)
            for j in np.unique(f): t = f == j; E = ((V[t][:, None] - V[~t])**2).sum(2); k = E.argpartition(5, 1)[:, :5]; q[t] = y[~t][k].mean(1)
            L[n].append(1 - ((y - q)**2).sum() / ((y - y.mean())**2).sum())
    for n, v in L.items(): print(n, "R2 mediano", np.median(v).round(2), "quartis", np.quantile(v, [.25, .75]).round(2))


def num_areas():
    g = np.random.default_rng(0); n = 64; u = np.arange(n); L = []
    for _ in range(200):
        f = sum(g.normal() * np.cos(2 * np.pi * (a * u[:, None] + b * u) / n + g.uniform(0, 6.3)) for a in range(3) for b in range(3) if a + b); f = f / f.std(); X, Y = f + 3 * g.normal(size=(2, n, n)); L.append([np.corrcoef(*(Z.reshape(n // k, k, n // k, k).mean((1, 3)).ravel() for Z in (X, Y)))[0, 1] for k in (1, 4, 8, 16)])
    print("correlação por célula e em blocos de lado 4, 8, 16", np.mean(L, 0), "desvio", np.std(L, 0))


if __name__ == "__main__":
    F = [fig_tissot, fig_milnor, fig_classes, fig_funil, fig_moran, tab_validacao, num_areas]
    principal({f.__name__: f for f in F}, F)
