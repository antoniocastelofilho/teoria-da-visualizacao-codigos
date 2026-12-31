"""Capítulo 15: as escalas de dois mapas em quatro latitudes."""
import numpy as np
from escalas_mapa import escalas_mapa

# livro
mercator = lambda l, p: (l, np.arctanh(np.sin(p)))
iguais = lambda l, p: (l, np.sin(p))
for graus in 0, 15, 30, 60:
    p = np.radians(graus)
    m = escalas_mapa(mercator, 0, p)
    a = escalas_mapa(iguais, 0, p)
    print(graus, m.round(2), m.prod().round(2),
          a.round(2), a.prod().round(2))
# fim
