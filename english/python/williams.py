import numpy as np


def williams(n):
    """Orders of n conditions, with n even. Each one comes
    right after each other one exactly once."""
    a = np.arange(n)
    first = np.where(a % 2, (a + 1) // 2, -(a // 2) % n)
    return (first + a[:, None]) % n
