import numpy as np
from scipy.optimize import minimize
# attraction d^a on the edges, repulsion 1/d on all pairs
def forces(A, Y0, a=2):
    """Positions of minimum energy, starting from Y0. A is
    the adjacency matrix of a connected graph."""
    def energy(y):
        Y = y.reshape(Y0.shape)
        V = Y[:, None] - Y
        d = np.linalg.norm(V, axis=-1) + np.eye(len(Y))
        E = A * d**(a + 1) / (a + 1) - np.log(d)
        f = A * d**(a - 1) - 1 / d**2
        g = np.einsum('ij,ijk->ik', f, V)
        return E.sum() / 2, g.ravel()
    r = minimize(energy, Y0.ravel(), jac=True,
                 method="L-BFGS-B",
                 options={"maxiter": 3000})
    return r.x.reshape(Y0.shape)
