"""Generates the figures and the numbers in the tables of Chapter 21."""
from figures_base import *
from kmeans import kmeans
from cluster_names import cluster_names
from tsne import tsne
from spectrogram import spectrogram
from figures_ch17 import read
from stream import stream
from sparse_weights import sparse_weights
from tfidf import tfidf
from word_vectors import word_vectors


def machado():
    M = load("machado"); return M["words"], M["text"].astype(int), M["start"], M["titles"], M["years"]


def chunks(sizes, g):
    """Cuts each novel into chunks of random size. Returns counts, novel and size."""
    P, T, I, _, _ = machado(); C, r = [], []
    for k in range(len(I) - 1):
        i = I[k]
        while i + (t := int(g.choice(sizes))) <= I[k + 1]: C.append(np.bincount(T[i:i + t], minlength=len(P))); r.append(k); i += t
    C = np.array(C, float); return C, np.array(r), C.sum(1)


def nearest(X):
    D = (X**2).sum(1)[:, None] + (X**2).sum(1) - 2 * X @ X.T; np.fill_diagonal(D, np.inf); return D.argmin(1)


def fig_texts():
    P, T, I, titles, year = machado(); g = np.random.default_rng(0); C, r, n = chunks([300, 3000], g); p = np.bincount(T) / len(T); print("words", len(T), "vocabulary", len(P), "chunks", len(C), "short", (n == 300).sum(), "|p|^2", (p**2).sum(), "of the most common", P[np.argsort(-p)[:8]])
    X = tfidf(C); so = np.array([(C[r == k] > 0).any(0) for k in range(10)]).sum(0) > 1; Y = tfidf(C[:, so]); print("words in more than one novel", so.sum())
    for name, Z in (("counts", C), ("frequencies", C / n[:, None]), ("counts, cosine", C / np.linalg.norm(C, axis=1)[:, None]), ("tf-idf, cosine", X), ("tf-idf without single-novel words", Y)): v = nearest(Z); print(f"{name}: neighbor from the same novel {(r[v] == r).mean():.3f}, of the same size {(n[v] == n).mean():.3f}")
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained")
    for a, Z, t, c in ((ax[0], C, "counts", [colors[int(m == 3000)] for m in n]), (ax[1], X, "tf-idf, norm $1$", [colors[int(year[k] > 1879)] for k in r])):
        U, s, _ = np.linalg.svd(Z - Z.mean(0), full_matrices=False); print(t, "fraction of the variance", (s[:2]**2).sum() / (s**2).sum(), "corr. axis 1 and size", np.corrcoef(U[:, 0], n)[0, 1]); a.scatter(*(U[:, :2] * s[:2]).T, c=c, s=4, lw=0); a.set_title(t); a.set_xticks([]); a.set_yticks([])
    F = np.bincount(T); b = ax[2]
    for k in range(10):
        w = T[I[k]:I[k + 1]]; c = np.bincount(w); c = c[c > 0]; m = np.unique(np.geomspace(100, len(w), 40).astype(int)); q = m / len(w); b.plot(m / 1000, np.array([(1 - (1 - x)**c).sum() for x in q]) / 1000, lw=.8, color=colors[int(year[k] > 1879)]); print(titles[k], len(w), len(c), "in 20 thousand:", round((1 - (1 - 20000 / len(w))**c).sum()))
    b.set_title("vocabulary (thousands)"); b.set_xlabel("words read (thousands)"); save(fig, "txt_texts")


def tab_words():
    P, T, *_ = machado(); F = np.bincount(T); voc = np.argsort(-F, kind="stable")[:6000]; pos = -np.ones(len(P), int); pos[voc] = np.arange(6000); U, s, V = word_vectors(pos[T], 6000)
    N = {}
    for a in (0, .5, 1):
        W = U * s**a; W /= np.linalg.norm(W, axis=1)[:, None]
        for w in ("dinheiro", "deputado", "capitu", "casamento", "chapéu"): N[w, a] = [str(P[voc[j]]) for j in np.argsort(-W @ W[pos[np.searchsorted(P, w)]])[1:6]]
        K = np.argsort(-W[:1000] @ W.T, 1)[:, 1:11]; N[a] = K
    for k, v in N.items():
        if isinstance(k, tuple): print(k, v)
    print("shared neighbors, out of 10, for the 1000 most common: 0 and 1:", np.mean([len(set(a) & set(b)) for a, b in zip(N[0], N[1])]), "0 e 1/2:", np.mean([len(set(a) & set(b)) for a, b in zip(N[0], N[.5])]))


def fig_attention():
    g = np.random.default_rng(3); n, d = 14, 4; V = g.standard_normal((n, d)); K = g.standard_normal((n, d)); Q = K + .5 * g.standard_normal((n, d)); A = np.exp(Q @ K.T / 2); A /= A.sum(1, keepdims=True)
    B = np.array([sparse_weights(a, V, a) for a in A]); print("same output", abs(A @ V - B @ V).max(), "positive weights", (B > 1e-9).sum(1), "largest weight on the same item", (A.argmax(1) == B.argmax(1)).sum(), "mean weight that changed place", abs(A - B).sum(1).mean() / 2)
    fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained", width_ratios=[1, 1, .42])
    for a, M, t, c in ((ax[0], A, "weights $A$", "Blues"), (ax[1], B, "other weights, $A'$", "Blues"), (ax[2], A @ V, "output", "RdBu")): h = abs(M).max(); im = a.imshow(M, cmap=c, vmin=0 if c == "Blues" else -h, vmax=max(A.max(), B.max()) if c == "Blues" else h, interpolation="nearest"); a.set_xticks([]); a.set_yticks([]); a.set_title(t)
    ax[0].set_ylabel("reading item"); ax[0].set_xlabel("item read"); ax[1].set_xlabel("item read"); save(fig, "txt_attention")


def fig_stream():
    P, T, I, _, _ = machado(); w = P[T[I[7]:I[8]]]; names = ["capitu", "escobar", "ezequiel", "sancha", "justina"]; m = 60; x = (np.arange(len(w)) + .5) / len(w); u = (np.arange(m) + .5) / m; F = np.array([np.exp(-(u[:, None] - x[w == q])**2 / 2 / .02**2).sum(1) for q in names]); print({q: int((w == q).sum()) for q in names})
    fig, ax = plt.subplots(3, 1, figsize=(WIDTH, 3.1), layout="constrained", sharex=True); tones = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#999999"]
    for a, k, t in zip(ax, ("zero", "symmetric", "calm"), ("zero baseline", "symmetric baseline", "least-slope baseline")):
        G = stream(F, k); print(t, "sum of the squared slopes", (np.diff(G)**2).sum())
        for i, q in enumerate(names): a.fill_between(u, G[i], G[i + 1], color=tones[i], lw=.4, ec="w", label=q.capitalize())
        a.set_title(t); a.set_yticks([]); a.spines[:].set_visible(False); a.set_xlim(0, 1)
    ax[2].set_xticks([0, .5, 1], ["beginning", "middle", "end"]); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=5); save(fig, "txt_stream")


def sound(R=8000):
    t = np.arange(R) / R; x = np.sin(2 * np.pi * 440 * t) + np.sin(2 * np.pi * 466.16 * t)
    for c in (.5, .52): x[int(c * R)] += 25
    return x


def fig_sound():
    R = 8000; x = sound(R); fig, ax = plt.subplots(1, 3, figsize=(WIDTH, 1.75), layout="constrained", sharey=True)
    for a, m in zip(ax, (64, 256, 1024)): S = spectrogram(x, m, 8); f = np.fft.rfftfreq(m, 1 / R); k = f < 1000; a.imshow(np.log10(S[k] + 1e-3), origin="lower", aspect="auto", cmap="Greys", vmin=-1, vmax=np.log10(S[k].max()), extent=[m / 2 / R, 1 - m / 2 / R, -R / m / 2, f[k][-1] + R / m / 2], interpolation="nearest"); a.set_title(f"window of {round(1000 * m / R)} ms"); a.set_xlim(.35, .65); a.set_ylim(250, 700); a.set_xlabel("time (s)")
    ax[0].set_ylabel("frequency (Hz)"); save(fig, "txt_sound")


def tab_digits():
    X, r, _ = read("digits"); D = np.linalg.norm(X[:, None] - X, axis=-1); np.fill_diagonal(D, np.inf); G = X.reshape(-1, 8, 8); S = np.zeros_like(G); S[:, :, 1:] = G[:, :, :-1]; s = np.linalg.norm(S - G, axis=(1, 2)); o = np.where(r[:, None] != r, D, np.inf).min(1); np.fill_diagonal(D, np.nan)
    print("shifted", np.median(s), "nearest neighbor", np.median(np.nanmin(D, 1)), "nearest of another digit", np.median(o), "any pair", np.nanmedian(D), "fraction where the shifted one is farther than another digit", (s > o).mean())


def fig_context():
    P, T, *_ = machado(); F = np.bincount(T); voc = np.argsort(-F, kind="stable")[:6000]; pos = -np.ones(len(P), int); pos[voc] = np.arange(6000); U, s, V = word_vectors(pos[T], 6000); W = U * np.sqrt(s); g = np.random.default_rng(0); C, r, n = chunks([1000], g); D = C[:, voc]; X = D @ W / D.sum(1)[:, None]; w = np.log(len(D) / (D > 0).sum(0).clip(1)); Xi = (D * w) @ W / (D @ w)[:, None]; L = {}
    cos = lambda Z: Z / np.linalg.norm(Z, axis=1)[:, None]; i, j = np.triu_indices(len(X), 1); o = r[i] != r[j]
    for k, Z in (("mean", X), ("mean, centered", X - X.mean(0)), ("rare, centered", Xi - Xi.mean(0))): Z = cos(Z); S = Z @ Z.T; q = S[i, j]; L[k] = q; print(k, "mean cosine", q.mean(), "different novels: mean and 95%", q[o].mean(), np.quantile(q[o], .95), "minimum", q.min(), "same novel", q[~o].mean(), "neighbor from the same novel", (r[nearest(Z)] == r).mean())
    print("predicted |m|^2/(|m|^2+s^2)", (X.mean(0)**2).sum() / (X**2).sum(1).mean(), "chunks", len(X)); Z = cos(Xi - Xi.mean(0)); q, _, _ = min((kmeans(Z, Z[g.choice(len(Z), 6, False)]) for _ in range(30)), key=lambda t: t[2]); N = cluster_names(D, q, 3)
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.1), layout="constrained", width_ratios=[1, 1.35]); a = ax[0]; h = np.linspace(-1, 1, 81); a.hist(L["mean"], h, density=True, color=colors[1], label="as they come"); a.hist(L["mean, centered"], h, density=True, color=colors[0], alpha=.8, label="without the mean"); a.set_yticks([]); a.set_xlabel("cosine between two chunks"); a.legend(fontsize=7.5, loc="upper left")
    a = ax[1]; E, l, _ = np.linalg.svd(Z, full_matrices=False); Y, _ = tsne(np.sqrt(np.maximum(2 - 2 * Z @ Z.T, 0)), 30, (E * l)[:, :2]); a.scatter(*Y.T, s=3, c=q, cmap="Dark2", lw=0)
    for k in range(6): t = [str(P[voc[x]]) for x in N[k]]; print(k, (q == k).sum(), t, np.bincount(r[q == k], minlength=10)); a.text(*np.median(Y[q == k], 0), "\n".join(t), fontsize=6.5, ha="center", va="center", bbox=dict(fc="w", ec="none", alpha=.75, pad=.5))
    bare(a, "clusters with their words"); save(fig, "txt_context")


if __name__ == "__main__":
    F = [fig_texts, tab_words, fig_attention, fig_stream, fig_sound, tab_digits, fig_context]
    main({f.__name__: f for f in F}, F)
