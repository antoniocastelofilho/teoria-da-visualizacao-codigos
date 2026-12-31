import numpy as np


def place_labels(P, w, h):
    """Labels w by h with a corner at each point. Accepts,
    from left to right, those that do not overlap."""
    cand = [(x + dx * w, y + dy * h, i)
            for i, (x, y) in enumerate(P)
            for dx in (0, -1) for dy in (0, -1)]
    placed = {}
    for x, y, i in sorted(cand):
        if i not in placed and all(
                abs(x - u) > w or abs(y - v) > h
                for u, v in placed.values()):
            placed[i] = x, y
    return placed
