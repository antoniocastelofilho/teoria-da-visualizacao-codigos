import zlib
import numpy as np


def comprime(f, eps):
    """Bytes que guardam f com erro de no máximo eps."""
    q = np.rint(f / (2 * eps)).astype(np.int32)
    for e in range(f.ndim):
        q = np.diff(q, axis=e, prepend=np.int32(0))
    b = q.astype("<i4").tobytes()
    b = np.frombuffer(b, np.uint8).reshape(-1, 4).T
    return zlib.compress(b.tobytes())


def expande(b, forma, eps):
    q = np.frombuffer(zlib.decompress(b), np.uint8)
    q = np.frombuffer(q.reshape(4, -1).T.tobytes(), "<i4")
    q = q.reshape(forma)
    for e in range(len(forma)):
        q = np.cumsum(q, axis=e, dtype=np.int32)
    return 2 * eps * q
