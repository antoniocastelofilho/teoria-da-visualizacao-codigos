"""Gera as figuras e os números das tabelas do capítulo 17."""
from figuras_base import *
from scipy.spatial.distance import pdist, squareform
from acaso import acaso
from componentes import componentes
from posicoes import posicoes
from procrustes import procrustes
from sorteia import sorteia
from vizinhos_comuns import vizinhos_comuns

dados = codigos / "dados"
# capitais: latitude e longitude da sede, em graus (IBGE), arredondadas
CAPITAIS = {"Porto Velho": (-8.76, -63.90), "Rio Branco": (-9.97, -67.82), "Manaus": (-3.12, -60.02), "Boa Vista": (2.82, -60.68), "Belém": (-1.46, -48.49), "Macapá": (0.03, -51.07), "Palmas": (-10.24, -48.36), "São Luís": (-2.54, -44.28), "Teresina": (-5.09, -42.80), "Fortaleza": (-3.72, -38.54), "Natal": (-5.79, -35.20), "João Pessoa": (-7.12, -34.86), "Recife": (-8.05, -34.88), "Maceió": (-9.67, -35.74), "Aracaju": (-10.91, -37.07), "Salvador": (-12.97, -38.50), "Belo Horizonte": (-19.92, -43.94), "Vitória": (-20.32, -40.34), "Rio de Janeiro": (-22.91, -43.20), "São Paulo": (-23.53, -46.64), "Curitiba": (-25.42, -49.26), "Florianópolis": (-27.59, -48.55), "Porto Alegre": (-30.03, -51.23), "Campo Grande": (-20.45, -54.63), "Cuiabá": (-15.60, -56.10), "Goiânia": (-16.69, -49.26), "Brasília": (-15.78, -47.93)}


def le(nome):
    """Números, rótulos e nomes das colunas de um arquivo .csv com o rótulo na última."""
    T = [l.split(",") for l in (dados / nome).read_text().split()]
    return np.array([l[:-1] for l in T[1:]], float), np.array([l[-1] for l in T[1:]]), T[0][:-1]


def fig_projecao():
    g = np.random.default_rng(3); c = np.array([[3., 0, 0], [-3, 1.2, 0], [0, -1.2, 1.3]]); r = np.repeat([0, 1, 2], 60); X = c[r] + g.normal(0, .42, (180, 3)); X -= X.mean(0); _, V, l = componentes(X, 3); print("variâncias", l.round(2), (l / l.sum()).round(3))
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.65), layout="constrained")
    for a, (i, j) in zip(ax, [(0, 1), (0, 2), (1, 2)]):
        Y = X @ V[:, [i, j]]; f = (l[i] + l[j]) / l.sum(); e = pdist(Y) / pdist(X); print(i, j, "fração", f.round(3), "razão mínima, mediana", e.min().round(4), np.median(e).round(3))
        for k in range(3): a.plot(*Y[r == k].T, "o^s"[k], ms=2.4, color=cores[k], alpha=.8, mew=0)
        limpa(a, f"{100 * f:.0f}% da variância"); a.set(aspect="equal", xlim=(-4.6, 4.6), ylim=(-3.2, 3.2))
    salva(fig, "pro_projecao")


def fig_escala():
    X, r, n = le("vinhos.csv"); print(X.shape, "desvios", dict(zip(n, X.std(0, ddof=1).round(2)))); Z = (X - X.mean(0)) / X.std(0, ddof=1)
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 2.5), layout="constrained")
    for a, D, t in zip(ax, (X, Z), ("nas unidades originais", "com desvio padrão 1")):
        Y, V, l = componentes(D, 2); s = np.sign(V[np.abs(V).argmax(0), [0, 1]]); Y, V = Y * s, V * s
        print(t, "frações", (l / l.sum())[:4].round(4), "acumulada", (l / l.sum()).cumsum()[[1, 2]].round(4), "\n ", {m: v.round(2).tolist() for m, v in zip(n, V)}); print("  vizinhos comuns com Z", vizinhos_comuns(Z, Y).mean().round(3))
        for k, m in enumerate("o^s"): a.plot(*Y[r == f"c{k + 1}"].T, m, ms=2.6, color=cores[k], alpha=.7, mew=0)
        R = .8 * abs(Y).max(0) if D is X else np.full(2, 5.2)
        for j, m in enumerate(n):
            if np.hypot(*V[j]) > .37 and m != "fenois":
                a.annotate("", R * V[j], (0, 0), arrowprops=dict(arrowstyle="->", lw=.9, shrinkA=0, shrinkB=0)); a.text(*(R * V[j] * 1.14), {"alcool": "álcool", "magnesio": "magnésio", "od280": "OD280"}.get(m, m), fontsize=7, ha="center", va="center", bbox=dict(fc="w", ec="none", alpha=.75, pad=.4))
        a.set_title(t); a.set(xlabel="1ª componente", ylabel="2ª componente"); a.locator_params(nbins=5)
    salva(fig, "pro_escala")


def fig_qualquer():
    g = np.random.default_rng(1); n, p = 200, 400; X = g.standard_normal((n, p)); X -= X.mean(0); Y, V, l = componentes(X, 2); print("maior variância", l[0].round(2), "Marchenko-Pastur", round((1 + np.sqrt(p / n))**2, 2), "fração em 2", (l[:2].sum() / l.sum()).round(4))
    t = np.linspace(0, 2 * np.pi, 120, endpoint=False); u = np.linspace(.18 * np.pi, .82 * np.pi, 44) + np.pi
    olhos = np.array([[-.36, .34], [.36, .34]])[np.arange(36) % 2] + .055 * g.standard_normal((36, 2)); alvo = np.concatenate([np.c_[np.cos(t), np.sin(t)], .58 * np.c_[np.cos(u), np.sin(u)], olhos]); alvo -= alvo.mean(0)
    A = np.linalg.pinv(X) @ alvo; F = X @ A; print("erro", abs(F - alvo).max(), "colunas de A: normas", np.linalg.norm(A, axis=0).round(3), "cosseno", (A[:, 0] @ A[:, 1] / np.linalg.norm(A[:, 0]) / np.linalg.norm(A[:, 1])).round(3)); Q = np.linalg.qr(A)[0]; Fq = X @ Q; print("fração da variância na segunda projeção", ((Fq**2).sum() / (X**2).sum()).round(5), "esperada ao acaso", 2 / p); d = pdist(X); print("distâncias: média, desvio/média, min/max", d.mean().round(2), (d.std() / d.mean()).round(4), (d.min() / d.max()).round(3))
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained")
    for a, Z, m in zip(ax, (X[:, :2], Y, F), ("duas colunas", "duas componentes", "outras duas direções")): a.plot(*Z.T, "o", ms=2, color=cores[0], mew=0); limpa(a, m); a.set_aspect("equal"); q = abs(Z).max() * 1.08; a.set(xlim=(-q, q), ylim=(-q, q))
    salva(fig, "pro_qualquer")


def esfera(P, R=6371.):
    """Distâncias pelo círculo máximo, em km."""
    a, b = np.radians(P).T; u = np.c_[np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)]; return R * 2 * np.arcsin(np.clip(np.linalg.norm(u[:, None] - u, axis=-1) / 2, 0, 1))


def fig_capitais():
    nomes = list(CAPITAIS); P = np.array(list(CAPITAIS.values())); D = esfera(P); Y, a = posicoes(D, 2); print("autovalores / maior", (a / a[0]).round(5)); c = P.mean(0); Z = np.c_[(P[:, 1] - c[1]) * np.cos(np.radians(c[0])), P[:, 0] - c[0]] * np.pi / 180 * 6371; Y = procrustes(Y, Z); E = abs(squareform(pdist(Y)) - D); i = np.triu_indices(len(D), 1); print("erro das distâncias: mediana, máximo (km)", np.median(E[i]).round(1), E[i].max().round(1), "par", [nomes[k] for k in np.unravel_index(E.argmax(), E.shape)], "maior distância", D.max().round(0), "erro relativo máximo", (E[i] / D[i]).max().round(4))
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 2.7), layout="constrained", width_ratios=(1.45, 1)); b = ax[0]; b.plot(*(Y.T / 1000), "o", ms=3, color=cores[0])
    lado = {"João Pessoa": (4, 1, "left"), "Recife": (4, -3, "left"), "Natal": (4, 2, "left"), "Maceió": (4, -5, "left"), "Aracaju": (4, -5, "left"), "São Paulo": (-4, 1, "right"), "Belo Horizonte": (-4, 1, "right"), "Belém": (4, -4, "left"), "Teresina": (-4, -5, "right"), "Brasília": (4, 2, "left"), "Goiânia": (-4, -6, "right")}
    for m, y in zip(nomes, Y / 1000): dx, dy, h = lado.get(m, (4, -2, "left")); b.annotate(m, y, (dx, dy), textcoords="offset points", fontsize=5.8, ha=h)
    b.set(aspect="equal", xlabel="km / 1000", xlim=(-2.2, 2.5)); b.spines[:].set_visible(False); b.set_yticks([]); b.set_xticks([-2, -1, 0, 1, 2]); b.set_title("posições a partir das distâncias"); b = ax[1]; b.axhline(0, color=".7", lw=.6); b.plot(np.arange(1, 28), a / a[0], "o", ms=3, color=cores[1]); b.set(xlabel="ordem"); b.set_yscale("symlog", linthresh=.001); b.set_yticks([1, .1, .01, .001, 0, -.001, -.01], ["1", "0,1", "0,01", "0,001", "0", "−0,001", "−0,01"]); b.minorticks_off(); b.set_title("autovalores / maior")
    salva(fig, "pro_capitais")


def fig_espectro():
    X, r, _ = le("digitos.csv"); l = componentes(X, 1)[2]; q = acaso(X); m = int(np.argmax(l < q)); f = l.cumsum() / l.sum(); print(X.shape, "acima do acaso", m, "fração", f[m - 1].round(3), "90% em", int((f < .9).sum()) + 1, "colunas constantes", (X.std(0) == 0).sum())
    fig, ax = plt.subplots(1, 2, figsize=(LARG, 2.1), layout="constrained", width_ratios=(1, 1.1)); a = ax[0]; a.plot(np.arange(1, 41), l[:40], "o-", ms=2.5, lw=.8, color=cores[0], label="dígitos"); a.plot(np.arange(1, 41), q[:40], "--", lw=1, color=cores[1], label="colunas embaralhadas"); a.legend(fontsize=7); a.set(xlabel="componente", ylabel="variância", ylim=(0, None)); a = ax[1]; Y = componentes(X, 2)[0]; print("fração em 2", f[1].round(3))
    for k in range(10): c = plt.cm.tab10(k); a.plot(*Y[r == str(k)].T, "o", ms=1.6, color=c, alpha=.35, mew=0); a.text(*np.median(Y[r == str(k)], 0), str(k), color=np.array(c[:3]) * .6, fontsize=11, ha="center", va="center", weight="bold")
    limpa(a, "duas componentes"); a.set_aspect("equal"); salva(fig, "pro_espectro")


def tab_dimensao():
    X = le("digitos.csv")[0]; d = pdist(X); _, _, l = componentes(X, 1); f = l.cumsum() / l.sum(); C = componentes(X, 64)[0]
    for k in (2, 5, 10, 20, 40, 64):
        s = [k, f[k - 1].round(3)]
        for Y in (C[:, :k], sorteia(X, k)): e = pdist(Y) / d; s += [np.quantile(e, [.05, .5, .95]).round(2).tolist(), vizinhos_comuns(X, Y).mean().round(3)]
        print(*s)


def fig_sorteio():
    X = le("digitos.csv")[0]; d = pdist(X); fig, a = plt.subplots(figsize=(.72 * LARG, 1.75), layout="constrained"); n = len(X)
    for k, c in zip((2, 20, 200, 1000), cores + ["k"]):
        e = (pdist(sorteia(X, k, 1)) / d)**2; print(k, "95% centrais", np.quantile(e, [.025, .975]).round(3), "extremos", e.min().round(3), e.max().round(3)); a.hist(np.sqrt(e), np.linspace(0, 2.5, 126), density=True, histtype="step", color=c, lw=1.1)
        a.text({2: .32, 20: .72, 200: 1.09, 1000: 1.035}[k], {2: .95, 20: 2.7, 200: 5.8, 1000: 12}[k], f"$k={k}$", color=c, fontsize=8, ha="left" if k > 20 else "right")
    a.set(xlabel="distância na projeção / distância nos dados", yticks=[], xlim=(0, 2.5)); a.spines["left"].set_visible(False); print("k do teorema", {(m, e): int(np.ceil(2 * np.log(m) / (e**2 / 4 - e**3 / 6))) for m in (1000, n, 10**6) for e in (.1, .2, .5)}); salva(fig, "pro_sorteio")


def tab_ruido():
    g = np.random.default_rng(0); n = 100
    for p in (2, 10, 50, 100, 1000):
        s = []
        for _ in range(200 if p < 1000 else 40):
            z = g.standard_normal((n, p)); Z = z.copy(); Z[:, 0] *= np.sqrt(3); a = componentes(z, 1)[2][0]; _, V, b = componentes(Z, 1); s.append((a, b[0], np.degrees(np.arccos(abs(V[0, 0])))))
        print(p, "ruído", np.mean(s, 0).round(2), "(1+raiz(p/n))^2", round((1 + np.sqrt(p / n))**2, 2))


if __name__ == "__main__":
    F = [fig_projecao, fig_escala, fig_qualquer, tab_ruido, fig_capitais, fig_espectro, tab_dimensao, fig_sorteio]
    principal({f.__name__: f for f in F}, F)
