import numpy as np
from scipy.optimize import minimize
# atração d^a nas ligações, repulsão 1/d em todos os pares
def forcas(A, Y0, a=2):
    """Posições de energia mínima, a partir de Y0. A é a
    matriz de adjacência de uma rede conexa."""
    def energia(y):
        Y = y.reshape(Y0.shape)
        V = Y[:, None] - Y
        d = np.linalg.norm(V, axis=-1) + np.eye(len(Y))
        E = A * d**(a + 1) / (a + 1) - np.log(d)
        f = A * d**(a - 1) - 1 / d**2
        g = np.einsum('ij,ijk->ik', f, V)
        return E.sum() / 2, g.ravel()
    r = minimize(energia, Y0.ravel(), jac=True,
                 method="L-BFGS-B",
                 options={"maxiter": 3000})
    return r.x.reshape(Y0.shape)
