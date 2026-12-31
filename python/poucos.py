import numpy as np
from scipy.optimize import linprog

def poucos(a, V, custo):
    """Outros pesos de atenção com a mesma saída a @ V:
    um vértice, com no máximo d + 1 pesos positivos."""
    M = np.vstack([V.T, np.ones(len(a))])
    r = linprog(custo, A_eq=M, b_eq=M @ a,
                method="highs-ds")
    return r.x
