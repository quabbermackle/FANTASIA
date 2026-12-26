import numpy as np

from context import fantasia
from fantasia.dual import Dual
import fantasia.metrics.base as base
import fantasia.metrics.kerr_bl as kerr

x = np.pi/2.
y = Dual(np.pi/2., 1.0)

M = 1.
a = 1.

g = kerr.Kerr_BL(np.array([M, a]))

coord = np.array([0., 10., x, x/2])

print(base.dgcov_byName(g, coord, '00', 1))

print(base.dgcov_ijk(g, coord, 0, 0, 1))

deta = []
for i in range(4):
    for j in range(4):
        for k in range(4):

            dijk = base.dgcov_ijk(g, coord, i, j, k)

            deta.append(dijk)

            # if dijk != 0:
            #     print(f'dg{i}{j}/d{k} = {dijk}')

gc, dgc = g.partials_cov(coord)

deta = np.array(deta).reshape(dgc.shape)

print(f'partials by free function: \n{deta}\n')
print(f'partials by object method: \n{dgc}\n')
