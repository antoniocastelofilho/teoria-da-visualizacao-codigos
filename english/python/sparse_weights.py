import numpy as np
from scipy.optimize import linprog

def sparse_weights(a, V, cost):
    """Other attention weights with the same output a @ V:
    a vertex, with at most d + 1 positive weights."""
    M = np.vstack([V.T, np.ones(len(a))])
    r = linprog(cost, A_eq=M, b_eq=M @ a,
                method="highs-ds")
    return r.x
