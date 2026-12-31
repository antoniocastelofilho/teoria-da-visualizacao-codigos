import numpy as np


CORNERS = np.array([[k & 1, k >> 1 & 1, k >> 2 & 1]
                    for k in range(8)])
FACES = [(0, 4, 6, 2), (1, 3, 7, 5), (0, 1, 5, 4),
         (2, 6, 7, 3), (0, 2, 3, 1), (4, 5, 7, 6)]


# book
def face_segments(case):
    """Links each entry to an exit, face by face. Bit k
    of case is the sign of corner k."""
    follow = {}
    for F in FACES:            # counterclockwise from outside
        s = [case >> k & 1 for k in F]
        side = [tuple(sorted((F[i], F[(i+1) % 4])))
                for i in range(4)]
        for i in range(4):
            j = (i + 1) % 4
            if not s[i] and s[j]:    # from entry to exit
                while s[(j + 1) % 4]:
                    j = (j + 1) % 4
                follow[side[i]] = side[j]
    return follow
# end


def loops(case):
    """Cycles of cube edges, following the segments."""
    follow = face_segments(case)
    cycles = []
    while follow:
        a, b = follow.popitem()
        cycle = [a]
        while b != a:
            cycle.append(b)
            b = follow.pop(b)
        cycles.append(cycle)
    return cycles
