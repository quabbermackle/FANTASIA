import numpy as np

from context import fantasia
from fantasia.dual import Dual
import fantasia.metrics.base as base
from fantasia.metrics.kerr_rat import Kerr_Rat

x = np.pi/2.
y = Dual(np.pi/2., 1.0)

M = 1.
a = 1.

g = Kerr_Rat(np.array([M, a]))

coord = np.array([0., 10., x, x/2])

gc, dgc = g.partials_cov(coord)

print(f'partials: \n{dgc}\n')

print(f'contravariant: \n{g.con(coord)}\n')
print(f'matrix inverse of covariant: \n{np.linalg.inv(g.cov(coord))}\n')