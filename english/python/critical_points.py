import numpy as np


def critical_points(V):
    """Zeros of the field, linear on each grid triangle, with
    the Jacobian matrix (in grid units)."""
    P, J = [], []
    for i, j in np.ndindex(V.shape[0] - 1, V.shape[1] - 1):
        for t in ([(0, 0), (1, 0), (1, 1)],
                  [(0, 0), (1, 1), (0, 1)]):
            x = np.add(t, (i, j)).astype(float)
            v = np.array([V[i + a, j + b] for a, b in t])
            A = np.vstack([v.T, np.ones(3)])
            if abs(np.linalg.det(A)) < 1e-14:
                continue
            b = np.linalg.solve(A, [0, 0, 1])
            if (b >= 0).all():
                P.append(b @ x)
                J.append(np.linalg.solve(
                    x[1:] - x[0], v[1:] - v[0]).T)
    return np.array(P), np.array(J)
