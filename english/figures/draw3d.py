"""From geometry to image: camera, rasterization, lighting and PNG output."""
import struct, zlib
import numpy as np


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-300)


class Camera:
    """Camera at 'eye', looking at 'target'. fov in degrees; fov=0 gives an orthographic projection,
    and then 'height' is the height of the window in world units."""
    def __init__(self, eye, target, up=(0, 0, 1), fov=30., height=None, size=(400, 300)):
        self.eye, self.target = np.array(eye, float), np.array(target, float)
        self.w = unit(self.eye - self.target)              # points backward
        self.u = unit(np.cross(up, self.w))                # right
        self.v = np.cross(self.w, self.u)                  # up
        self.size, self.ortho = size, fov == 0
        d = np.linalg.norm(self.eye - self.target)
        self.win_h = height if height else 2 * d * np.tan(np.radians(fov) / 2)
        self.d = d

    def project(self, P):
        """Coordinates (column, row) in pixels and depth along the camera axis."""
        q = np.asarray(P, float) - self.eye
        x, y, z = q @ self.u, q @ self.v, -(q @ self.w)
        k = 1. if self.ortho else self.d / np.maximum(z, 1e-9)
        W, H = self.size
        return np.stack([W / 2 + x * k * H / self.win_h, H / 2 - y * k * H / self.win_h], -1), z

    def rays(self):
        """Origin and unit direction of the ray through the center of each pixel, (H, W, 3)."""
        W, H = self.size
        c, l = np.meshgrid(np.arange(W) + .5, np.arange(H) + .5)
        s = self.win_h / H
        q = (c - W / 2)[..., None] * s * self.u + (H / 2 - l)[..., None] * s * self.v
        if self.ortho:
            return self.eye + q, np.broadcast_to(-self.w, q.shape)
        return np.broadcast_to(self.eye, q.shape), unit(q - self.d * self.w)


def rasterize(cam, P, T, chunk=4_000_000):
    """z-buffer. Returns, per pixel, the visible triangle (-1 on the background), the barycentric
    coordinates and the depth."""
    W, H = cam.size
    p, z = cam.project(P)
    a, b, c = p[T[:, 0]], p[T[:, 1]], p[T[:, 2]]
    zi = 1 / z if not cam.ortho else z                     # what varies linearly on the screen
    area = (b[:, 0]-a[:, 0])*(c[:, 1]-a[:, 1]) - (b[:, 1]-a[:, 1])*(c[:, 0]-a[:, 0])
    lim = np.array([W, H])
    lo = np.clip(np.ceil(np.minimum(np.minimum(a, b), c) - .5), 0, lim).astype(int)
    hi = np.clip(np.floor(np.maximum(np.maximum(a, b), c) - .5) + 1, 0, lim).astype(int)
    m = np.maximum(hi - lo, 0)
    n = np.where((abs(area) > 1e-12) & (z[T].min(1) > 1e-6), m[:, 0] * m[:, 1], 0)
    depth, who = np.full(W * H, np.inf), np.full(W * H, -1)
    bar = np.zeros((W * H, 3))
    order = np.flatnonzero(n)
    for part in np.array_split(order, max(1, int(n.sum()) // chunk + 1)):
        if not len(part):
            continue
        t = np.repeat(part, n[part])                       # one fragment per pixel of the box
        k = np.arange(len(t)) - np.repeat(np.cumsum(n[part]) - n[part], n[part])
        x, y = lo[t, 0] + k % m[t, 0], lo[t, 1] + k // m[t, 0]
        q = np.stack([x + .5, y + .5], -1)
        def side(e, f):
            return (f[t, 0]-e[t, 0])*(q[:, 1]-e[t, 1]) - (f[t, 1]-e[t, 1])*(q[:, 0]-e[t, 0])
        l = np.stack([side(b, c), side(c, a), side(a, b)], -1) / area[t, None]
        ok = np.all(l >= 0, 1)
        t, l, pix = t[ok], l[ok], (y * W + x)[ok]
        s = (l * zi[T[t]]).sum(1)
        d = s if cam.ortho else 1 / s
        if not cam.ortho:                                  # perspective correction
            l = l * zi[T[t]] * d[:, None]
        o = np.lexsort((d, pix))                           # the closest one at each pixel
        o = o[np.r_[True, pix[o][1:] != pix[o][:-1]]] if len(o) else o
        o = o[d[o] < depth[pix[o]]]
        depth[pix[o]], who[pix[o]], bar[pix[o]] = d[o], t[o], l[o]
    return who.reshape(H, W), bar.reshape(H, W, 3), depth.reshape(H, W)


def normals(P, T):
    """Vertex normals: mean of the face normals, weighted by area."""
    n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N = np.stack([np.bincount(T.ravel(), np.repeat(n[:, e], 3), len(P)) for e in range(3)], -1)
    return unit(N)


def phong(n, v, l, color, ka=.25, kd=.7, ks=.25, shininess=30, two_sided=True):
    """Blinn-Phong model with directional light l and direction to the viewer v (unit vectors)."""
    if two_sided:
        n = np.where((n * v).sum(-1, keepdims=True) < 0, -n, n)
    diff = np.clip((n * l).sum(-1, keepdims=True), 0, 1)
    spec = np.clip((n * unit(l + v)).sum(-1, keepdims=True), 0, 1)**shininess * (diff > 0)
    return np.clip(color * (ka + kd * diff) + ks * spec, 0, 1)


def render(cam, P, T, color=(.45, .62, .82), N=None, light=None, background=(1, 1, 1), samples=2, **mat):
    """Image (H, W, 3) of a mesh. color: a single one, one per vertex or one per triangle.
    N=False uses the face normal; samples is the supersampling per axis."""
    import copy
    c = copy.copy(cam); c.size = (cam.size[0] * samples, cam.size[1] * samples)
    T = np.asarray(T)
    who, bar, depth = rasterize(c, P, T)
    vis = who >= 0
    t, l = who[vis], bar[vis][..., None]
    if N is None:
        N = normals(P, T)
    n = unit(np.cross(P[T[t, 1]]-P[T[t, 0]], P[T[t, 2]]-P[T[t, 0]]) if N is False else (l * N[T[t]]).sum(1))
    x = (l * P[T[t]]).sum(1)
    v = np.broadcast_to(cam.w, x.shape) if cam.ortho else unit(cam.eye - x)
    light = unit(cam.w + .5 * cam.v - .5 * cam.u) if light is None else unit(np.array(light, float))
    color = np.asarray(color, float)
    if color.ndim == 2:
        color = (l * color[T[t]]).sum(1) if len(color) == len(P) else color[t]
    img = np.empty(who.shape + (3,)); img[:] = background
    img[vis] = phong(n, v, light, color, **mat)
    return box_average(img, samples)


def box_average(img, k):
    """Mean over k x k blocks."""
    H, W = img.shape[0] // k, img.shape[1] // k
    return img[:H*k, :W*k].reshape(H, k, W, k, -1).mean((1, 3))


def write_png(path, img):
    """Writes a PNG file from an image (H, W, 3) with values in [0, 1]."""
    b = (np.clip(img, 0, 1) * 255 + .5).astype(np.uint8)
    H, W, _ = b.shape
    lines = b"".join(b"\0" + l.tobytes() for l in b)
    def chunk(name, d):
        return struct.pack(">I", len(d)) + name + d + struct.pack(">I", zlib.crc32(name + d))
    with open(path, "wb") as a:
        a.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(lines)) + chunk(b"IEND", b""))
