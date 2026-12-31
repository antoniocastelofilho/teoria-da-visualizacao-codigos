"""Chapter 16."""


def axis_orders(d):
    """For even d, d/2 orders of the axes in which each pair
    of axes is adjacent in exactly one order."""
    z = [(-1)**(i + 1) * ((i + 1) // 2) for i in range(d)]
    return [[(j + v) % d for v in z]
            for j in range(d // 2)]
