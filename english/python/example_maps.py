"""Chapter 15: the scales of two maps at four latitudes."""
import numpy as np
from map_scales import map_scales

# book
mercator = lambda l, p: (l, np.arctanh(np.sin(p)))
equal_area = lambda l, p: (l, np.sin(p))
for degrees in 0, 15, 30, 60:
    p = np.radians(degrees)
    m = map_scales(mercator, 0, p)
    a = map_scales(equal_area, 0, p)
    print(degrees, m.round(2), m.prod().round(2),
          a.round(2), a.prod().round(2))
# end
