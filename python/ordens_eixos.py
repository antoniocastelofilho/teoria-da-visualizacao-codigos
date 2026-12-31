"""Capítulo 16."""


def ordens_eixos(d):
    """Para d par, d/2 ordens dos eixos em que cada par de
    eixos é vizinho em exatamente uma ordem."""
    z = [(-1)**(i + 1) * ((i + 1) // 2) for i in range(d)]
    return [[(j + v) % d for v in z]
            for j in range(d // 2)]
