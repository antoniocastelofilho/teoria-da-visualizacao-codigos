"""Upper convex hull of a ROC curve."""

def upper_hull(f, v):
    """Indices of the curve points on the upper convex hull."""
    h = []
    for i in range(len(f)):
        while len(h) > 1 and ((f[h[-1]] - f[h[-2]]) * (v[i] - v[h[-2]])
                              >= (v[h[-1]] - v[h[-2]]) * (f[i] - f[h[-2]])):
            h.pop()
        h.append(i)
    return h
