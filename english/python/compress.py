import zlib
import numpy as np


def compress(f, eps):
    """Bytes that store f with error of at most eps."""
    q = np.rint(f / (2 * eps)).astype(np.int32)
    for e in range(f.ndim):
        q = np.diff(q, axis=e, prepend=np.int32(0))
    b = q.astype("<i4").tobytes()
    b = np.frombuffer(b, np.uint8).reshape(-1, 4).T
    return zlib.compress(b.tobytes())


def decompress(b, shape, eps):
    q = np.frombuffer(zlib.decompress(b), np.uint8)
    q = np.frombuffer(q.reshape(4, -1).T.tobytes(), "<i4")
    q = q.reshape(shape)
    for e in range(len(shape)):
        q = np.cumsum(q, axis=e, dtype=np.int32)
    return 2 * eps * q
