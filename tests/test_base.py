import numpy as np

from context import fantasia
from fantasia.dual import Dual
import fantasia.metrics.base as base

x = np.pi/2.
y = Dual(np.pi/2., 1.0)

g = base.Minkowski()

coord = np.array([0., 10., x, x/2])

gc, dgc = g.partials_cov(coord)

print(f'partials: \n{dgc}\n')
