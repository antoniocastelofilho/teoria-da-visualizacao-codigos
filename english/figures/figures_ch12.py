"""Generates the figures and the numbers in the tables of Chapter 12."""
from figures_base import *
from figures_ch17 import CAPITALS
from nice_ticks import nice_ticks
from place_labels import place_labels

UF = {"Porto Velho": "RO", "Rio Branco": "AC", "Manaus": "AM", "Boa Vista": "RR", "Belém": "PA", "Macapá": "AP", "Palmas": "TO", "São Luís": "MA", "Teresina": "PI", "Fortaleza": "CE", "Natal": "RN", "João Pessoa": "PB", "Recife": "PE", "Maceió": "AL", "Aracaju": "SE", "Salvador": "BA", "Belo Horizonte": "MG", "Vitória": "ES", "Rio de Janeiro": "RJ", "São Paulo": "SP", "Curitiba": "PR", "Florianópolis": "SC", "Porto Alegre": "RS", "Campo Grande": "MS", "Cuiabá": "MT", "Goiânia": "GO", "Brasília": "DF"}


def fig_bars():
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.7), layout="constrained"); v = np.array([91, 93, 94]); n = ["A", "B", "C"]
    a = ax[0]; a.bar(n, v, color=colors[0], width=.6); a.set_ylim(90, 94.4); a.set_title("correct (%), base 90"); print("ratios in the figure", (v - 90) / (v[0] - 90), "in the data", v / v[0], "errors", (100 - v) / (100 - v[0]))
    a = ax[1]; a.bar(n, 100 - v, color=colors[0], width=.6); a.set_title("errors (%), base 0"); a = ax[2]; a.plot(v, n, "o", color=colors[0], ms=5); a.set_xlim(90, 95); a.margins(y=.3); a.grid(axis="y", lw=.5, color=".85"); a.invert_yaxis(); a.set_title("correct (%), dots"); save(fig, "mrk_bars")


def fig_axes():
    t = np.linspace(0, 50, 200); loss = 2.1 * np.exp(-t / 9) + .25; ac = 60 + 34 * (1 - np.exp(-t / 14)); fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.55), layout="constrained")
    f = loss / 2.6; g = (ac - ac[0]) / np.ptp(ac)
    for a, t0 in zip(ax, (4, 15, 35)):
        k = abs(t - t0).argmin(); lam = min((1 - f[k]) / (g.max() - g[k]), f[k] / g[k]); a.plot(t, f, color=colors[0], label="loss"); a.plot(t, f[k] + lam * (g - g[k]), color=colors[1], label="accuracy"); a.set_ylim(-.02, 1.02); a.set_yticks([]); a.set_title(f"epoch ${t0}$"); a.set_xticks([0, 50])
    ax[2].legend(fontsize=7, loc="upper right")
    a = ax[3]; a.plot(ac, loss, color=colors[2]); a.set_title("without time"); a.set_xlabel("accuracy (%)"); a.set_ylabel("loss"); save(fig, "mrk_axes")


def fig_labels():
    n = list(CAPITALS); P = np.array([CAPITALS[k][::-1] for k in n]); fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.5), layout="constrained")
    for a, (w, h) in zip(ax, ((2.6, 1.7), (4.6, 3.0))):
        R = place_labels(P, w, h); a.plot(*P.T, "o", ms=2.2, color=colors[1]); print("size", w, h, "placed", len(R), "of", len(P)); a.set_xlim(-73, -29); a.set_ylim(-34, 6.5)
        for i, (x, y) in R.items(): a.add_patch(plt.Rectangle((x, y), w, h, fc="#eef3f8", ec=".7", lw=.4, zorder=0)); a.text(x + w / 2, y + h / 2, UF[n[i]], ha="center", va="center", fontsize=4.6 * w / 2.6 * .95)
        a.set_aspect("equal"); bare(a, f"${len(R)}$ labels out of ${len(P)}$")
    save(fig, "mrk_labels")


def tab_ticks():
    for a, b in ((0, 1), (13.2, 87.9), (-.013, .021), (0, 2.6), (1978, 2026)): print(a, b, [nice_ticks(a, b, m).round(6).tolist() for m in (5, 10)])


if __name__ == "__main__":
    F = [fig_bars, fig_axes, fig_labels, tab_ticks]
    main({f.__name__: f for f in F}, F)
