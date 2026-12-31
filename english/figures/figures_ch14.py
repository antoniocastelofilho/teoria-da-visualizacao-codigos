"""Generates the figures and the numbers in the tables of Chapter 14."""
from figures_base import *
from autocorrelation import autocorrelation
from alignment import alignment
from exponential import exponential
from moving_average import moving_average
from thin_series import thin_series


def fig_window():
    g = np.random.default_rng(3); t = np.linspace(0, 1, 600); f = np.sin(2 * np.pi * t) + np.exp(-((t - .7) / .03)**2); y = f + .5 * g.standard_normal(600); fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 1.55), layout="constrained", sharex=True)
    for a, k in zip(ax, (2, 12, 60)): z = moving_average(y, k); a.plot(t, y, ".", ms=1, color=".75"); a.plot(t, f, color=colors[1], lw=.8); a.plot(t, z, color=colors[0], lw=1); a.set_title(f"${2 * k + 1}$ items"); a.set_ylim(-2.4, 2.4); print(k, "error", ((z - f)**2).mean().round(4))
    r = g.standard_normal(600) * .5; ax[3].plot(t, r, ".", ms=1, color=".75"); ax[3].plot(t, moving_average(r, 12), color=colors[0], lw=1); ax[3].set_title("noise only, enlarged"); ax[3].set_ylim(-.5, .5); ax[1].tick_params(labelleft=False); ax[2].tick_params(labelleft=False); ax[0].set_xticks([0, 1]); save(fig, "ser_window")


def fig_exponential():
    g = np.random.default_rng(5); n = 1000; t = np.arange(n); f = .3 + 2 * np.exp(-t / 120) + np.where(t > 700, .4 * (t - 700) / 300, 0); y = f + .15 * g.standard_normal(n); fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 1.95), layout="constrained", gridspec_kw={"width_ratios": [1.5, 1]}); a = ax[0]; a.plot(t, y, color=".85", lw=.4); a.plot(t, f, "k", lw=.8, label="without noise")
    for c, m in zip(colors, (.9, .99)): z = exponential(y, m); a.plot(t, z, color=c, lw=1, label="$\\alpha=" + str(m) + "$"); print(m, "lag", m / (1 - m), "minimum at", z.argmin(), "error at step 200", (z[200] - f[200]).round(3), "var factor", (1 - m) / (1 + m))
    a.legend(fontsize=7.5); a.set_xlabel("step"); a.set_ylabel("loss"); a = ax[1]; ws = np.array([1, 3, 9, 25, 75, 201]); r = g.standard_normal(200000); S = np.r_[0, np.cumsum(r)]; Z = [(lambda s: np.mean(s[1:] * s[:-1] < 0))(S[w:] - S[:-w]) for w in ws]; a.loglog(ws, 1 / np.array(Z), "o", ms=3.5, color=colors[0]); v = np.geomspace(1, 201, 100); a.loglog(v, np.pi / np.arccos(1 - 1 / v), color=colors[0], lw=.8); a.set_xlabel("items in the window"); a.set_title("steps between sign changes"); a.set_yticks([2, 5, 10, 30], ["$2$", "$5$", "$10$", "$30$"]); a.minorticks_off(); print(ws, 1 / np.array(Z), np.pi / np.arccos(1 - 1 / ws)); save(fig, "ser_exponential")


def cycle_series():
    t = np.linspace(0, 14, 1400); u = t % 1; h = 1 + .4 * np.sin(np.floor(t) * 1.9); return t, h * np.where(u < .3, u / .3, (1 - u) / .7)


def fig_aspect():
    t, y = cycle_series(); fig = plt.figure(figsize=(WIDTH, 2.5)); s = np.abs(np.diff(y) / np.diff(t)); L = 4.6
    for b, H, n in ((.68, 1.2, "tall"), (.40, L / 14 / np.median(s) * np.ptp(y), "median slope at $45^\\circ$"), (.12, .1, "short")): a = fig.add_axes([.03, b if H < 1 else .56, L / WIDTH, H / 2.5]); a.plot(t, y, color=colors[0], lw=.8); a.axis("off"); a.set_xlim(0, 14); print(n, "height", round(H, 3), "width/height", round(L / H, 1)); a.margins(y=0)
    save(fig, "ser_aspect")


def pixels(t, y, w, h, lim):
    """Pixels touched by the line in an image of w by h."""
    b = np.linspace(t[0], t[-1], w + 1); v = np.interp(b, t, y); c = np.minimum(((t - t[0]) / (t[-1] - t[0]) * w).astype(int), w - 1); lo, hi = np.minimum(v[:-1], v[1:]), np.maximum(v[:-1], v[1:]); np.minimum.at(lo, c, y); np.maximum.at(hi, c, y); q = lambda z: np.clip((z - lim[0]) / (lim[1] - lim[0]) * h, 0, h - 1).astype(int); r = np.arange(h)[:, None]; return (r >= q(lo)) & (r <= q(hi))


def long_series(n=200000):
    g = np.random.default_rng(8); t = np.arange(n) / n; y = np.cumsum(g.standard_normal(n)) / 150 + .15 * g.standard_normal(n); y[[31234, 90500, 150321]] += [2.5, -2.2, 3]; return t, y


def fig_thinning():
    t, y = long_series(); w, h = 300, 80; lim = (y.min(), y.max()); P = pixels(t, y, w, h, lim); k = thin_series(t, y, w); e = np.linspace(0, len(t) - 1, len(k)).astype(int); c = np.arange(len(t)) * len(k) // len(t); m = lambda z: np.bincount(c, z) / np.bincount(c); fig, ax = plt.subplots(2, 2, figsize=(WIDTH, 2.3), layout="constrained")
    for a, (n, Q) in zip(ax.flat, (("all items", P), ("four per column", pixels(t[k], y[k], w, h, lim)), ("items at a fixed step", pixels(t[e], y[e], w, h, lim)), ("means per block", pixels(m(t), m(y), w, h, lim)))): a.imshow(np.where(Q, .15, 1.), cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="nearest", aspect="auto"); a.set_title(n); a.set_xticks([]); a.set_yticks([]); print(n, "kept", len(k), "lit", P.sum(), "different", (P ^ Q).sum())
    save(fig, "ser_thinning")


def fig_cycle():
    g = np.random.default_rng(9); d = np.arange(140); p = np.array([1, 1.05, 1.1, 1.08, .95, .4, .3]); p -= p.mean(); f = 2 + .004 * d + .25 * np.sin(d / 25); y = f + p[d % 7] + .05 * g.standard_normal(140); fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained")
    for a, k in zip(ax, (2, 3)): a.plot(d, y, color=".8", lw=.6); a.plot(d[k:-k], moving_average(y, k)[k:-k], color=colors[0], lw=1); a.set_title(f"window of ${2 * k + 1}$ days"); a.set_xlabel("day"); print(2 * k + 1, "std of the remainder", (moving_average(y, k) - f)[k:-k].std().round(3))
    a = ax[2]
    for s in range(20): a.plot(range(7), (y - f)[7 * s:7 * s + 7], color=colors[0], lw=.4, alpha=.5)
    a.plot(range(7), p, color=colors[1], lw=1.2); a.set_xticks(range(7), "MTWTFSS"); a.set_title("overlaid weeks"); save(fig, "ser_cycle")


def tab_alignment():
    t = np.linspace(0, 1, 100); f = lambda t: np.exp(-((t - .4) / .08)**2) + .6 * np.exp(-((t - .7) / .05)**2); x = f(t); C = {"slower": f(t**1.4), "half the height": .5 * x, "constant at the mean": np.full(100, x.mean())}
    for n, y in C.items(): print(n, "point by point", abs(x - y).sum().round(1), "aligned", alignment(x, y).round(1))
    print("no triangle inequality:", [alignment(*map(np.array, q)) for q in (([0., 0, 1], [0., 1]), ([0., 1], [0., 1, 1]))])


def fig_pressure():
    d = load("catarina"); i, j = abs(d["lon"] + 47).argmin(), abs(d["lat"] + 23.5).argmin(); y = d["p"][:, i, j] / 20; print("place", d["lon"][i], d["lat"][j], "n", len(y), "range", y.min(), y.max()); r = autocorrelation(y, 48); k = 24; t = np.arange(len(y)); m = np.full(len(y), np.nan); m[12:-12] = np.convolve(y, np.r_[.5, np.ones(23), .5] / 24, "valid"); z = y - m; u = ~np.isnan(z); rz = autocorrelation(z[u], 48); print("autocorrelation without the 24 h mean, at 6, 12, 18, 24", rz[[6, 12, 18, 24]], "of the series", r[[6, 12, 24]], "chance band", 1.96 / np.sqrt(u.sum()), "amplitude", z[u].std())
    c = np.array([z[u & (t % 24 == h)].mean() for h in range(24)]); print("maxima of the cycle (UTC)", np.argsort(-c)[:4], "minima", np.argsort(c)[:4]); a0 = 96; diff = y[24:a0] - y[:a0 - 24]; s1 = np.diff(y[:a0]).std(); print("std of the step", s1, "mean absolute error: repeat the last value", abs(y[a0:] - y[a0 - 1]).mean(), "repeat the day", abs(y[a0:] - y[a0 - 24:a0]).mean())
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained", width_ratios=[1.3, 1.1, 1]); a = ax[0]; a.plot(t / 24, y, color=colors[0], lw=.9); a.plot(t / 24, m, color=colors[1], lw=1.2); a.set_xlabel("days"); a.set_title("pressure (hPa)"); a.set_xticks(range(6)); a = ax[1]; b = 1.96 / np.sqrt(u.sum()); a.axhspan(-b, b, color=".9"); a.vlines(range(1, 49), 0, rz[1:], color=colors[0], lw=1); a.axhline(0, color="k", lw=.5); a.set_xticks([0, 12, 24, 36, 48]); a.set_xlabel("lag (h)"); a.set_title("autocorrelation")
    a = ax[2]; g = np.random.default_rng(3); q = np.arange(41); R = np.c_[np.zeros(20000), np.cumsum(g.normal(size=(20000, 40)), 1)]; a.fill_between(q, -1.96 * np.sqrt(q), 1.96 * np.sqrt(q), color=".88"); a.plot(q, R[:6].T, color=colors[0], lw=.6); a.set_xlabel("steps ahead"); a.set_title("$95\\%$ bands"); f = .9; w = np.sqrt((1 - f**(2 * q)) / (1 - f**2)); a.plot(q, 1.96 * w, "--", color=colors[1], lw=.9); a.plot(q, -1.96 * w, "--", color=colors[1], lw=.9); print("walks that leave the band in some of the 40 steps", (abs(R[:, 1:]) > 1.96 * np.sqrt(q[1:])).any(1).mean()); save(fig, "ser_pressure")


if __name__ == "__main__":
    F = [fig_window, fig_exponential, fig_aspect, fig_thinning, fig_cycle, tab_alignment, fig_pressure]
    main({f.__name__: f for f in F}, F)
