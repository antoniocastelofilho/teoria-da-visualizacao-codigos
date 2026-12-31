"""Gera as figuras e os números das tabelas do capítulo 1."""
from itertools import permutations, product
from figuras_base import *
from auc import auc
from ocupacao import ocupacao
from testa_figura import testa_figura


def fig_barras():
    p = np.array([.91, .93])
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained")
    for a, y, lim, t in zip(ax, (p, p, 1 - p), ((.90, .935), (0, 1), (0, .1)),
                            ("acurácia, a partir de 0,90", "acurácia, a partir de 0", "erro, a partir de 0")):
        a.bar(["A", "B"], y, color=cores[:2], width=.6)
        a.set_ylim(lim); a.set_title(t); a.tick_params(axis="x", length=0)
        a.set_yticks(np.linspace(lim[0], lim[1], 3) if lim[1] != .935 else [.90, .91, .92, .93])
        a.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}".replace(".", ","))
    salva(fig, "fig_barras")


def fig_ocupacao():
    g = np.random.default_rng(1)
    def nuvem(n):
        x = np.where(g.random((n, 1)) < .85, g.normal([.42, .5], .11, (n, 2)), g.normal([.68, .5], .035, (n, 2)))
        return x[((x >= 0) & (x < 1)).all(1)]
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained")
    for a, n in zip(ax, (400, 40000)):
        x = nuvem(n)
        a.plot(*x.T, "o", ms=1.6, mew=0, color=cores[0], rasterized=True)
        a.set_title(f"{len(x) // 100 * 100:,} pontos".replace(",", " "))
    n, _ = ocupacao(x, (60, 60))
    ax[2].imshow(n.T, origin="lower", extent=(0, 1, 0, 1), cmap="Blues", interpolation="nearest")
    ax[2].set_title("contagem por célula")
    for a in ax:
        a.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[], aspect="equal")
        a.spines[:].set_visible(True)
    salva(fig, "fig_ocupacao")


def fig_confusao():
    g = np.random.default_rng(4)
    grupos = np.repeat([0, 1, 2], [3, 3, 2])
    C = np.where(grupos[:, None] == grupos, .22, .01) + .03 * g.random((8, 8))
    C[np.diag_indices(8)] = .6
    C /= C.sum(1, keepdims=True)
    o = np.array([5, 0, 7, 3, 1, 6, 4, 2])
    fig, ax = plt.subplots(1, 2, figsize=(3.6, 1.8), layout="constrained")
    for a, q, t in zip(ax, (o, np.arange(8)), ("ordem do arquivo", "classes agrupadas")):
        a.imshow(C[np.ix_(q, q)], cmap="Blues", vmin=0)
        nomes = ["abcdefgh"[k] for k in np.argsort(o)[q]]
        a.set_xticks(range(8), nomes); a.set_yticks(range(8), nomes); a.tick_params(length=0)
        a.spines[:].set_visible(False); a.set_title(t)
    salva(fig, "fig_confusao")


def tab_notas():
    g = np.random.default_rng(0)
    n = 4000
    p = g.beta(1.2, 1.8, n)
    y = (g.random(n) < p).astype(int)
    for nome, q in (("p", p), ("p^2", p**2), ("raiz", p**.5), ("posto", (p.argsort().argsort() + .5) / n)):
        print(f"{nome:6s} AUC {auc(q, y):.3f} acurácia {((q > .5) == y).mean():.3f} Brier {((q - y)**2).mean():.3f}"
              f" média {q.mean():.3f}")
    print("freq de positivos", y.mean())


def tab_testes():
    ex = [tuple(zip(o, (dict(zip("ABC", v))[k] for k in o))) for v in product((1, 2, 3), repeat=3) for o in permutations("ABC")]
    figs = {"na ordem do arquivo, com nomes": lambda t: t,
            "por valor decrescente, empates na ordem do arquivo": lambda t: tuple(sorted(t, key=lambda c: -c[1])),
            "por valor decrescente, empates por nome": lambda t: tuple(sorted(t, key=lambda c: (-c[1], c[0]))),
            "sem nomes, por valor": lambda t: tuple(sorted(v for _, v in t)),
            "fração do total, por nome": lambda t: tuple(sorted((k, round(v / sum(w for _, w in t), 9)) for k, v in t))}
    print(len(ex), "representações", len(ex) * (len(ex) - 1) // 2, "pares; mesmo dado:", 27 * 15)
    for nome, f in figs.items():
        print(nome, testa_figura(ex, frozenset, f))


def tab_ocupacao():
    g = np.random.default_rng(0)
    forma = (300, 200)
    N = 60000
    for n in (10**3, 10**4, 10**5, 10**6):
        u = g.random((n, 2))
        z = g.normal(.5, .1, (n, 2)) % 1
        teor = 1 - N * -np.expm1(n * np.log1p(-1 / N)) / n
        print(n, f"teoria {teor:.4f} uniforme {ocupacao(u, forma)[1]:.4f} normal {ocupacao(z, forma)[1]:.4f}")


if __name__ == "__main__":
    principal(globals(), [fig_barras, fig_ocupacao, fig_confusao, tab_notas, tab_testes, tab_ocupacao])
