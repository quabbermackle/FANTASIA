import numpy as np

from context import fantasia
from fantasia.dual import Dual
from fantasia.metrics.kerr_ks import Kerr_KS

x = np.pi/2.
y = Dual(np.pi/2., 1.0)

M = 1.
a = 1.

g = Kerr_KS(np.array([M, a]))

coord = np.array([0., 10., x, x/2])

gc, dgc = g.partials_cov(coord)

print(f'partials: \n{dgc}\n')