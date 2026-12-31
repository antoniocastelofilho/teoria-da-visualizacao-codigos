"""Gera as figuras e os números das tabelas do capítulo 23."""
from figuras_base import *
from scipy.stats import binom, norm
from bradley import bradley
from fila import fila
from figuras_cap17 import le
from permutacao import permutacao
from williams import williams


def fig_fila():
    X, r, n = le("vinhos.csv"); C = np.corrcoef(X.T); print("correlações", {(n[i], n[j]): round(C[i, j], 2) for i in range(13) for j in range(i) if .2 < abs(C[i, j]) < .32}); g = np.random.default_rng(12)
    x, y = X[:, n.index("alcool")], X[:, n.index("cinzas")]; print("r", np.corrcoef(x, y)[0, 1]); F, k = fila(x, y, 12, g); print("lugar", k + 1, "correlações da fila", [round(np.corrcoef(*q)[0, 1], 2) for q in F])
    fig, ax = plt.subplots(2, 6, figsize=(LARG, 1.95), layout="constrained")
    for i, (a, q) in enumerate(zip(ax.flat, F)): a.plot(*q, ".", ms=1.5, color=cores[0]); a.set_xticks([]); a.set_yticks([]); a.set_title(str(i + 1), fontsize=7.5, pad=2); a.spines[:].set_visible(True); a.spines[:].set_linewidth(.5)
    salva(fig, "ava_fila")


def exagero(l, z=1.959964):
    """Poder e média do efeito significativo dividida pelo efeito, para efeito de l erros padrão."""
    p = norm.sf(z - l) + norm.cdf(-z - l); m = (l * norm.sf(z - l) + norm.pdf(z - l) - l * norm.cdf(-z - l) + norm.pdf(-z - l)) / p; return p, m / l, norm.cdf(-z - l) / p


def fig_amostra():
    z = norm.ppf(.975) + norm.ppf(.8); print("(za+zb)^2", z**2); fig, ax = plt.subplots(1, 2, figsize=(LARG, 1.9), layout="constrained"); a = ax[0]; d = np.linspace(.2, 1.2, 100)
    a.semilogy(d, 4 * z**2 / d**2, color=cores[1], label="grupos separados")
    for h, e in ((.5, "-"), (.8, "--")): a.semilogy(d, 2 * (1 - h) * z**2 / d**2, e, color=cores[0], label=f"mesma pessoa, $\\rho={str(h).replace('.', '{,}')}$"); print(h, [(q, 4 * z**2 / q**2, 2 * (1 - h) * z**2 / q**2) for q in (.2, .5, .8)])
    a.set_yticks([10, 100, 1000], ["10", "100", "1000"]); a.set_xlabel("efeito, em desvios padrão"); a.set_ylabel("pessoas"); a.legend(fontsize=7); a = ax[1]; l = np.linspace(.3, 4, 200); P, E, S = exagero(l); a.plot(P, E, color=cores[0]); a.axhline(1, color=".6", lw=.6); a.set_ylim(0, 6); a.set_xlabel("poder"); a.set_ylabel("exagero do efeito publicado")
    for q in (.1, .2, .5, .8): i = abs(P - q).argmin(); print("poder", q, "exagero", E[i].round(2), "sinal trocado", S[i].round(3))
    salva(fig, "ava_amostra")


def tab_estudo():
    """Simula um estudo com 4 figuras e efeito de ordem, em ordem fixa, sorteada e de Williams."""
    print("fila: valor-p com 5 pessoas, 2 acertos, m=20:", binom.sf(1, 5, 1 / 20), "cota com a mesma fila", 5 / (2 * 20)); W = williams(4); print(W + 1); g = np.random.default_rng(0); n, tau = 24, np.array([0, 0, -.3, -.3]); ordem = -.25 * np.arange(4)
    for nome in ("fixa", "sorteada", "Williams"):
        R = []
        for _ in range(4000):
            O = {"fixa": np.tile(np.arange(4), (n, 1)), "sorteada": np.argsort(g.random((n, 4)), 1), "Williams": np.tile(W, (n // 4, 1))}[nome]; Y = np.zeros((n, 4)); i = np.arange(n)[:, None]; Y[i, O] = g.normal(0, 1, (n, 1)) + tau[O] + ordem + g.normal(0, .4, (n, 4)); R.append((Y[:, 1] - Y[:, 0]).mean())
        R = np.array(R); print(nome, "diferença estimada entre as figuras 2 e 1 (verdadeira 0):", R.mean().round(3), "desvio", R.std().round(3))
    y = g.normal(.25, .5, 16); print("permutação", permutacao(y, 9999, g), "média", y.mean())


def tab_pares():
    g = np.random.default_rng(5); t = np.array([1., .4, 0, -.5, -.9]); V = np.zeros((5, 5))
    for i in range(5):
        for j in range(i): k = g.binomial(30, 1 / (1 + np.exp(t[j] - t[i]))); V[i, j], V[j, i] = k, 30 - k
    print(V.astype(int), bradley(V).round(2))


if __name__ == "__main__":
    F = [fig_fila, fig_amostra, tab_estudo, tab_pares]
    principal({f.__name__: f for f in F}, F)
