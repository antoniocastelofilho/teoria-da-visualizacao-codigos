"""Vetores de palavras por contagem de vizinhanças e decomposição em valores
singulares (o logaritmo da razão entre a frequência observada e a esperada)."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds


def vetores_palavras(texto, n, janela=5, d=100):
    """texto: índices das palavras, com -1 nas que ficam fora do vocabulário
    de n palavras. Devolve U, s, V com P ~ U diag(s) V^T."""
    A = sp.csr_matrix((n, n))
    for k in range(1, janela + 1):
        a, b = texto[:-k], texto[k:]
        m = (a >= 0) & (b >= 0)
        A = A + sp.coo_matrix((np.ones(m.sum()), (a[m], b[m])), (n, n))
    A = (A + A.T).tocoo()
    s = np.asarray(A.sum(1)).ravel()
    P = np.log(A.data * A.sum() / s[A.row] / s[A.col])
    m = P > 0
    U, S, Vt = svds(sp.csr_matrix((P[m], (A.row[m], A.col[m])), (n, n)), d, random_state=0)
    o = np.argsort(-S)
    return U[:, o], S[o], Vt[o].T
