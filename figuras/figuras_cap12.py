"""Gera as figuras e os números das tabelas do capítulo 12."""
from figuras_base import *
from figuras_cap17 import CAPITAIS
from graduacao import graduacao
from rotulos import rotulos

UF = {"Porto Velho": "RO", "Rio Branco": "AC", "Manaus": "AM", "Boa Vista": "RR", "Belém": "PA", "Macapá": "AP", "Palmas": "TO", "São Luís": "MA", "Teresina": "PI", "Fortaleza": "CE", "Natal": "RN", "João Pessoa": "PB", "Recife": "PE", "Maceió": "AL", "Aracaju": "SE", "Salvador": "BA", "Belo Horizonte": "MG", "Vitória": "ES", "Rio de Janeiro": "RJ", "São Paulo": "SP", "Curitiba": "PR", "Florianópolis": "SC", "Porto Alegre": "RS", "Campo Grande": "MS", "Cuiabá": "MT", "Goiânia": "GO", "Brasília": "DF"}


def fig_barras():
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.7), layout="constrained"); v = np.array([91, 93, 94]); n = ["A", "B", "C"]
    a = ax[0]; a.bar(n, v, color=cores[0], width=.6); a.set_ylim(90, 94.4); a.set_title("acertos (%), base 90"); print("razões na figura", (v - 90) / (v[0] - 90), "nos dados", v / v[0], "erros", (100 - v) / (100 - v[0]))
    a = ax[1]; a.bar(n, 100 - v, color=cores[0], width=.6); a.set_title("erros (%), base 0"); a = ax[2]; a.plot(v, n, "o", color=cores[0], ms=5); a.set_xlim(90, 95); a.margins(y=.3); a.grid(axis="y", lw=.5, color=".85"); a.invert_yaxis(); a.set_title("acertos (%), pontos"); salva(fig, "mrc_barras")


def fig_eixos():
    t = np.linspace(0, 50, 200); perda = 2.1 * np.exp(-t / 9) + .25; ac = 60 + 34 * (1 - np.exp(-t / 14)); fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.55), layout="constrained")
    f = perda / 2.6; g = (ac - ac[0]) / np.ptp(ac)
    for a, t0 in zip(ax, (4, 15, 35)):
        k = abs(t - t0).argmin(); lam = min((1 - f[k]) / (g.max() - g[k]), f[k] / g[k]); a.plot(t, f, color=cores[0], label="perda"); a.plot(t, f[k] + lam * (g - g[k]), color=cores[1], label="acertos"); a.set_ylim(-.02, 1.02); a.set_yticks([]); a.set_title(f"época ${t0}$"); a.set_xticks([0, 50])
    ax[2].legend(fontsize=7, loc="upper right")
    a = ax[3]; a.plot(ac, perda, color=cores[2]); a.set_title("sem o tempo"); a.set_xlabel("acertos (%)"); a.set_ylabel("perda"); salva(fig, "mrc_eixos")


def fig_rotulos():
    n = list(CAPITAIS); P = np.array([CAPITAIS[k][::-1] for k in n]); fig, ax = plt.subplots(1, 2, figsize=(LARG, 2.5), layout="constrained")
    for a, (w, h) in zip(ax, ((2.6, 1.7), (4.6, 3.0))):
        R = rotulos(P, w, h); a.plot(*P.T, "o", ms=2.2, color=cores[1]); print("tamanho", w, h, "postos", len(R), "de", len(P)); a.set_xlim(-73, -29); a.set_ylim(-34, 6.5)
        for i, (x, y) in R.items(): a.add_patch(plt.Rectangle((x, y), w, h, fc="#eef3f8", ec=".7", lw=.4, zorder=0)); a.text(x + w / 2, y + h / 2, UF[n[i]], ha="center", va="center", fontsize=4.6 * w / 2.6 * .95)
        a.set_aspect("equal"); limpa(a, f"${len(R)}$ rótulos de ${len(P)}$")
    salva(fig, "mrc_rotulos")


def tab_graduacao():
    for a, b in ((0, 1), (13.2, 87.9), (-.013, .021), (0, 2.6), (1978, 2026)): print(a, b, [graduacao(a, b, m).round(6).tolist() for m in (5, 10)])


if __name__ == "__main__":
    F = [fig_barras, fig_eixos, fig_rotulos, tab_graduacao]
    principal({f.__name__: f for f in F}, F)
