"""Da geometria à imagem: câmera, rasterização, iluminação e gravação em PNG."""
import struct, zlib
import numpy as np


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


class Camera:
    """Câmera em 'olho', voltada para 'alvo'. abertura em graus; abertura=0 dá projeção ortográfica,
    e então 'altura' é a altura da janela em unidades do mundo."""
    def __init__(self, olho, alvo, cima=(0, 0, 1), abertura=30., altura=None, tam=(400, 300)):
        self.olho, self.alvo = np.array(olho, float), np.array(alvo, float)
        self.w = unit(self.olho - self.alvo)               # aponta para trás
        self.u = unit(np.cross(cima, self.w))              # direita
        self.v = np.cross(self.w, self.u)                  # cima
        self.tam, self.orto = tam, abertura == 0
        d = np.linalg.norm(self.olho - self.alvo)
        self.alt = altura if altura else 2 * d * np.tan(np.radians(abertura) / 2)
        self.d = d

    def projeta(self, P):
        """Coordenadas (coluna, linha) em pixels e profundidade ao longo do eixo da câmera."""
        q = np.asarray(P, float) - self.olho
        x, y, z = q @ self.u, q @ self.v, -(q @ self.w)
        k = 1. if self.orto else self.d / np.maximum(z, 1e-9)
        W, H = self.tam
        return np.stack([W / 2 + x * k * H / self.alt, H / 2 - y * k * H / self.alt], -1), z

    def raios(self):
        """Origem e direção unitária do raio pelo centro de cada pixel, (H, W, 3)."""
        W, H = self.tam
        c, l = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
        s = self.alt / H
        q = (c - W / 2)[..., None] * s * self.u + (H / 2 - l)[..., None] * s * self.v
        if self.orto:
            return self.olho + q, np.broadcast_to(-self.w, q.shape)
        return np.broadcast_to(self.olho, q.shape), unit(q - self.d * self.w)


def rasteriza(cam, P, T, bloco=4_000_000):
    """z-buffer. Devolve, por pixel, o triângulo visível (-1 no fundo), as coordenadas
    baricêntricas e a profundidade."""
    W, H = cam.tam
    p, z = cam.projeta(P)
    a, b, c = p[T[:, 0]], p[T[:, 1]], p[T[:, 2]]
    zi = 1 / z if not cam.orto else z                      # o que varia linearmente na tela
    area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    lim = np.array([W, H])
    lo = np.clip(np.ceil(np.minimum(np.minimum(a, b), c) - .5), 0, lim).astype(int)
    hi = np.clip(np.floor(np.maximum(np.maximum(a, b), c) - .5) + 1, 0, lim).astype(int)
    m = np.maximum(hi - lo, 0)
    n = np.where((abs(area) > 1e-12) & (z[T].min(1) > 1e-6), m[:, 0] * m[:, 1], 0)
    prof, quem = np.full(W * H, np.inf), np.full(W * H, -1)
    bar = np.zeros((W * H, 3))
    ordem = np.flatnonzero(n)
    for parte in np.array_split(ordem, max(1, int(n.sum()) // bloco + 1)):
        if not len(parte):
            continue
        t = np.repeat(parte, n[parte])                     # um fragmento por pixel da caixa
        k = np.arange(len(t)) - np.repeat(np.cumsum(n[parte]) - n[parte], n[parte])
        x, y = lo[t, 0] + k % m[t, 0], lo[t, 1] + k // m[t, 0]
        q = np.stack([x + .5, y + .5], -1)
        def lado(e, f):
            return (f[t, 0]-e[t, 0])*(q[:, 1]-e[t, 1]) - (f[t, 1]-e[t, 1])*(q[:, 0]-e[t, 0])
        l = np.stack([lado(b, c), lado(c, a), lado(a, b)], -1) / area[t, None]
        ok = np.all(l >= 0, 1)
        t, l, pix = t[ok], l[ok], (y * W + x)[ok]
        s = (l * zi[T[t]]).sum(1)
        d = s if cam.orto else 1 / s
        if not cam.orto:                                   # correção de perspectiva
            l = l * zi[T[t]] * d[:, None]
        o = np.lexsort((d, pix))                           # o mais próximo de cada pixel
        o = o[np.r_[True, pix[o][1:] != pix[o][:-1]]] if len(o) else o
        o = o[d[o] < prof[pix[o]]]
        prof[pix[o]], quem[pix[o]], bar[pix[o]] = d[o], t[o], l[o]
    return quem.reshape(H, W), bar.reshape(H, W, 3), prof.reshape(H, W)


def normais(P, T):
    """Normais de vértice: média das normais das faces, ponderada pela área."""
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.stack([np.bincount(T.ravel(), np.repeat(n[:, e], 3), len(P)) for e in range(3)], -1)
    return unit(N)


def phong(n, v, l, cor, ka=.25, kd=.7, ks=.25, brilho=30, dois_lados=True):
    """Modelo de Blinn-Phong com luz direcional l e direção ao observador v (unitários)."""
    if dois_lados:
        n = np.where((n * v).sum(-1, keepdims=True) < 0, -n, n)
    dif = np.clip((n * l).sum(-1, keepdims=True), 0, 1)
    esp = np.clip((n * unit(l + v)).sum(-1, keepdims=True), 0, 1)**brilho * (dif > 0)
    return np.clip(cor * (ka + kd * dif) + ks * esp, 0, 1)


def desenha(cam, P, T, cor=(.45, .62, .82), N=None, luz=None, fundo=(1, 1, 1), amostras=2, **mat):
    """Imagem (H, W, 3) de uma malha. cor: uma só, uma por vértice ou uma por triângulo.
    N=False usa a normal da face; amostras é a superamostragem por eixo."""
    import copy
    c = copy.copy(cam); c.tam = (cam.tam[0] * amostras, cam.tam[1] * amostras)
    T = np.asarray(T)
    quem, bar, prof = rasteriza(c, P, T)
    vis = quem >= 0
    t, l = quem[vis], bar[vis][..., None]
    if N is None:
        N = normais(P, T)
    n = unit(np.cross(P[T[t, 1]]-P[T[t, 0]], P[T[t, 2]]-P[T[t, 0]]) if N is False else (l * N[T[t]]).sum(1))
    x = (l * P[T[t]]).sum(1)
    v = np.broadcast_to(cam.w, x.shape) if cam.orto else unit(cam.olho - x)
    luz = unit(cam.w + .5 * cam.v - .5 * cam.u) if luz is None else unit(np.array(luz, float))
    cor = np.asarray(cor, float)
    if cor.ndim == 2:
        cor = (l * cor[T[t]]).sum(1) if len(cor) == len(P) else cor[t]
    img = np.empty(quem.shape + (3,)); img[:] = fundo
    img[vis] = phong(n, v, luz, cor, **mat)
    return reduz(img, amostras)


def reduz(img, k):
    """Média de blocos k x k."""
    H, W = img.shape[0] // k, img.shape[1] // k
    return img[:H*k, :W*k].reshape(H, k, W, k, -1).mean((1, 3))


def grava_png(arq, img):
    """Grava em PNG uma imagem (H, W, 3) com valores em [0, 1]."""
    b = (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)
    H, W, _ = b.shape
    linhas = b"".join(b"\0" + l.tobytes() for l in b)
    def bloco(nome, d):
        return struct.pack(">I", len(d)) + nome + d + struct.pack(">I", zlib.crc32(nome + d))
    with open(arq, "wb") as a:
        a.write(b"\x89PNG\r\n\x1a\n" + bloco(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
                + bloco(b"IDAT", zlib.compress(linhas)) + bloco(b"IEND", b""))
