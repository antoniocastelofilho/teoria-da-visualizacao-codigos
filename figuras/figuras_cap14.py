"""Gera as figuras e os números das tabelas do capítulo 14."""
from figuras_base import *
from autocorrelacao import autocorrelacao
from alinhamento import alinhamento
from exponencial import exponencial
from movel import movel
from reducao import reducao


def fig_janela():
    g = np.random.default_rng(3); t = np.linspace(0, 1, 600); f = np.sin(2 * np.pi * t) + np.exp(-((t - .7) / .03)**2); y = f + .5 * g.standard_normal(600); fig, ax = plt.subplots(1, 4, figsize=(LARG, 1.55), layout="constrained", sharex=True)
    for a, k in zip(ax, (2, 12, 60)): z = movel(y, k); a.plot(t, y, ".", ms=1, color=".75"); a.plot(t, f, color=cores[1], lw=.8); a.plot(t, z, color=cores[0], lw=1); a.set_title(f"${2 * k + 1}$ itens"); a.set_ylim(-2.4, 2.4); print(k, "erro", ((z - f)**2).mean().round(4))
    r = g.standard_normal(600) * .5; ax[3].plot(t, r, ".", ms=1, color=".75"); ax[3].plot(t, movel(r, 12), color=cores[0], lw=1); ax[3].set_title("só ruído, ampliado"); ax[3].set_ylim(-.5, .5); ax[1].tick_params(labelleft=False); ax[2].tick_params(labelleft=False); ax[0].set_xticks([0, 1]); salva(fig, "ser_janela")


def fig_exponencial():
    g = np.random.default_rng(5); n = 1000; t = np.arange(n); f = .3 + 2 * np.exp(-t / 120) + np.where(t > 700, .4 * (t - 700) / 300, 0); y = f + .15 * g.standard_normal(n); fig, ax = plt.subplots(1, 2, figsize=(LARG, 1.95), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]}); a = ax[0]; a.plot(t, y, color=".85", lw=.4); a.plot(t, f, "k", lw=.8, label="sem ruído")
    for c, m in zip(cores, (.9, .99)): z = exponencial(y, m); a.plot(t, z, color=c, lw=1, label="$\\alpha=" + str(m).replace(".", "{,}") + "$"); print(m, "atraso", m / (1 - m), "mínimo em", z.argmin(), "erro no passo 200", (z[200] - f[200]).round(3), "fator var", (1 - m) / (1 + m))
    a.legend(fontsize=7.5); a.set_xlabel("passo"); a.set_ylabel("perda"); a = ax[1]; ws = np.array([1, 3, 9, 25, 75, 201]); r = g.standard_normal(200000); S = np.r_[0, np.cumsum(r)]; Z = [(lambda s: np.mean(s[1:] * s[:-1] < 0))(S[w:] - S[:-w]) for w in ws]; a.loglog(ws, 1 / np.array(Z), "o", ms=3.5, color=cores[0]); v = np.geomspace(1, 201, 100); a.loglog(v, np.pi / np.arccos(1 - 1 / v), color=cores[0], lw=.8); a.set_xlabel("itens na janela"); a.set_title("passos entre trocas de sinal"); a.set_yticks([2, 5, 10, 30], ["$2$", "$5$", "$10$", "$30$"]); a.minorticks_off(); print(ws, 1 / np.array(Z), np.pi / np.arccos(1 - 1 / ws)); salva(fig, "ser_exponencial")


def serie_ciclos():
    t = np.linspace(0, 14, 1400); u = t % 1; h = 1 + .4 * np.sin(np.floor(t) * 1.9); return t, h * np.where(u < .3, u / .3, (1 - u) / .7)


def fig_aspecto():
    t, y = serie_ciclos(); fig = plt.figure(figsize=(LARG, 2.5)); s = np.abs(np.diff(y) / np.diff(t)); L = 4.6
    for b, H, n in ((.68, 1.2, "alta"), (.40, L / 14 / np.median(s) * np.ptp(y), "mediana das inclinações em $45^\\circ$"), (.12, .1, "baixa")): a = fig.add_axes([.03, b if H < 1 else .56, L / LARG, H / 2.5]); a.plot(t, y, color=cores[0], lw=.8); a.axis("off"); a.set_xlim(0, 14); print(n, "altura", round(H, 3), "largura/altura", round(L / H, 1)); a.margins(y=0)
    salva(fig, "ser_aspecto")


def pixels(t, y, w, h, lim):
    """Pixels tocados pela linha em uma imagem de w por h."""
    b = np.linspace(t[0], t[-1], w + 1); v = np.interp(b, t, y); c = np.minimum(((t - t[0]) / (t[-1] - t[0]) * w).astype(int), w - 1); lo, hi = np.minimum(v[:-1], v[1:]), np.maximum(v[:-1], v[1:]); np.minimum.at(lo, c, y); np.maximum.at(hi, c, y); q = lambda z: np.clip((z - lim[0]) / (lim[1] - lim[0]) * h, 0, h - 1).astype(int); r = np.arange(h)[:, None]; return (r >= q(lo)) & (r <= q(hi))


def serie_longa(n=200000):
    g = np.random.default_rng(8); t = np.arange(n) / n; y = np.cumsum(g.standard_normal(n)) / 150 + .15 * g.standard_normal(n); y[[31234, 90500, 150321]] += [2.5, -2.2, 3]; return t, y


def fig_reducao():
    t, y = serie_longa(); w, h = 300, 80; lim = (y.min(), y.max()); P = pixels(t, y, w, h, lim); k = reducao(t, y, w); e = np.linspace(0, len(t) - 1, len(k)).astype(int); c = np.arange(len(t)) * len(k) // len(t); m = lambda z: np.bincount(c, z) / np.bincount(c); fig, ax = plt.subplots(2, 2, figsize=(LARG, 2.3), layout="constrained")
    for a, (n, Q) in zip(ax.flat, (("todos os itens", P), ("quatro por coluna", pixels(t[k], y[k], w, h, lim)), ("itens a passo fixo", pixels(t[e], y[e], w, h, lim)), ("médias por bloco", pixels(m(t), m(y), w, h, lim)))): a.imshow(np.where(Q, .15, 1.), cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="nearest", aspect="auto"); a.set_title(n); a.set_xticks([]); a.set_yticks([]); print(n, "guardados", len(k), "acesos", P.sum(), "diferentes", (P ^ Q).sum())
    salva(fig, "ser_reducao")


def fig_ciclo():
    g = np.random.default_rng(9); d = np.arange(140); p = np.array([1, 1.05, 1.1, 1.08, .95, .4, .3]); p -= p.mean(); f = 2 + .004 * d + .25 * np.sin(d / 25); y = f + p[d % 7] + .05 * g.standard_normal(140); fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained")
    for a, k in zip(ax, (2, 3)): a.plot(d, y, color=".8", lw=.6); a.plot(d[k:-k], movel(y, k)[k:-k], color=cores[0], lw=1); a.set_title(f"janela de ${2 * k + 1}$ dias"); a.set_xlabel("dia"); print(2 * k + 1, "desvio do resto", (movel(y, k) - f)[k:-k].std().round(3))
    a = ax[2]
    for s in range(20): a.plot(range(7), (y - f)[7 * s:7 * s + 7], color=cores[0], lw=.4, alpha=.5)
    a.plot(range(7), p, color=cores[1], lw=1.2); a.set_xticks(range(7), "STQQSSD"); a.set_title("semanas sobrepostas"); salva(fig, "ser_ciclo")


def tab_alinha():
    t = np.linspace(0, 1, 100); f = lambda t: np.exp(-((t - .4) / .08)**2) + .6 * np.exp(-((t - .7) / .05)**2); x = f(t); C = {"mais lenta": f(t**1.4), "metade da altura": .5 * x, "constante na média": np.full(100, x.mean())}
    for n, y in C.items(): print(n, "ponto a ponto", abs(x - y).sum().round(1), "alinhada", alinhamento(x, y).round(1))
    print("sem desigualdade triangular:", [alinhamento(*map(np.array, q)) for q in (([0., 0, 1], [0., 1]), ([0., 1], [0., 1, 1]))])


def fig_pressao():
    d = np.load(codigos / "dados" / "catarina.npz"); i, j = abs(d["lon"] + 47).argmin(), abs(d["lat"] + 23.5).argmin(); y = d["p"][:, i, j] / 20; print("lugar", d["lon"][i], d["lat"][j], "n", len(y), "faixa", y.min(), y.max()); r = autocorrelacao(y, 48); k = 24; t = np.arange(len(y)); m = np.full(len(y), np.nan); m[12:-12] = np.convolve(y, np.r_[.5, np.ones(23), .5] / 24, "valid"); z = y - m; u = ~np.isnan(z); rz = autocorrelacao(z[u], 48); print("autocorrelação sem a média de 24 h, em 6, 12, 18, 24", rz[[6, 12, 18, 24]], "da série", r[[6, 12, 24]], "faixa do acaso", 1.96 / np.sqrt(u.sum()), "amplitude", z[u].std())
    c = np.array([z[u & (t % 24 == h)].mean() for h in range(24)]); print("máximos do ciclo (UTC)", np.argsort(-c)[:4], "mínimos", np.argsort(c)[:4]); a0 = 96; dif = y[24:a0] - y[:a0 - 24]; s1 = np.diff(y[:a0]).std(); print("desvio do passo", s1, "erro médio absoluto: repetir o último", abs(y[a0:] - y[a0 - 1]).mean(), "repetir o dia", abs(y[a0:] - y[a0 - 24:a0]).mean())
    fig, ax = plt.subplots(1, 3, figsize=(LARG, 1.75), layout="constrained", width_ratios=[1.3, 1.1, 1]); a = ax[0]; a.plot(t / 24, y, color=cores[0], lw=.9); a.plot(t / 24, m, color=cores[1], lw=1.2); a.set_xlabel("dias"); a.set_title("pressão (hPa)"); a.set_xticks(range(6)); a = ax[1]; b = 1.96 / np.sqrt(u.sum()); a.axhspan(-b, b, color=".9"); a.vlines(range(1, 49), 0, rz[1:], color=cores[0], lw=1); a.axhline(0, color="k", lw=.5); a.set_xticks([0, 12, 24, 36, 48]); a.set_xlabel("atraso (h)"); a.set_title("autocorrelação")
    a = ax[2]; g = np.random.default_rng(3); q = np.arange(41); R = np.c_[np.zeros(20000), np.cumsum(g.normal(size=(20000, 40)), 1)]; a.fill_between(q, -1.96 * np.sqrt(q), 1.96 * np.sqrt(q), color=".88"); a.plot(q, R[:6].T, color=cores[0], lw=.6); a.set_xlabel("passos à frente"); a.set_title("faixas de $95\\%$"); f = .9; w = np.sqrt((1 - f**(2 * q)) / (1 - f**2)); a.plot(q, 1.96 * w, "--", color=cores[1], lw=.9); a.plot(q, -1.96 * w, "--", color=cores[1], lw=.9); print("passeios que saem da faixa em algum dos 40 passos", (abs(R[:, 1:]) > 1.96 * np.sqrt(q[1:])).any(1).mean()); salva(fig, "ser_pressao")


if __name__ == "__main__":
    F = [fig_janela, fig_exponencial, fig_aspecto, fig_reducao, fig_ciclo, tab_alinha, fig_pressao]
    principal({f.__name__: f for f in F}, F)
