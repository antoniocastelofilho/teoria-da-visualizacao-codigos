"""Word vectors from neighborhood counts and singular value decomposition
(the logarithm of the ratio between observed and expected frequency)."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds


def word_vectors(text, n, window=5, d=100):
    """text: indices of the words, with -1 for those outside the vocabulary
    of n words. Returns U, s, V with P ~ U diag(s) V^T."""
    A = sp.csr_matrix((n, n))
    for k in range(1, window + 1):
        a, b = text[:-k], text[k:]
        m = (a >= 0) & (b >= 0)
        A = A + sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), (n, n))
    A = (A + A.T).tocoo()
    s = np.asarray(A.sum(1)).ravel()
    P = np.log(A.data * A.sum() / s[A.row] / s[A.col])
    m = P > 0
    U, S, Vt = svds(sp.csr_matrix((P[m], (A.row[m], A.col[m])), (n, n)), d, random_state=0)
    o = np.argsort(-S)
    return U[:, o], S[o], Vt[o].T
