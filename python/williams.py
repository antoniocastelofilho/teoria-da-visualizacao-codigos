import numpy as np


def williams(n):
    """Ordens de n condições, com n par. Cada uma vem logo
    depois de cada outra uma só vez."""
    a = np.arange(n)
    ida = np.where(a % 2, (a + 1) // 2, -(a // 2) % n)
    return (ida + a[:, None]) % n
