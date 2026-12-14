import numpy as np

from fantasia.dual import dual, df, partial_di, sin, cos

# minkowski metric in matrix format
eta = np.array([
    [-1., 0., 0., 0.],
    [ 0., 1., 0., 0.],
    [ 0., 0., 1., 0.],
    [ 0., 0., 0., 1.]
])

class metric4:
    # Generic 4d metric interface.
    # The user must be aware whether child overrides are covariant or contravariant,
    # since the Hamiltonian for geodesics in curved space uses the contravariant metric.
    # If a reference defines a covariant metric, take the matrix inverse
    # to find the contravariant form.

    # implementations must override at least one of these to True
    self.con = False
    self.cov = False

    def __init__(self, Param: np.ndarray):
        self.Param = Param

        # allows looping over indices, ie g[i][j](Coord)
        self.gij = [
            [self.g00, self.g01, self.g02, self.g03],
            [self.g10, self.g11, self.g12, self.g13],
            [self.g20, self.g21, self.g22, self.g23],
            [self.g30, self.g31, self.g32, self.g33]
        ]

        self.g = {
            'g00': self.g00,
            'g01': self.g01,
            'g02': self.g02,
            'g03': self.g03,

            'g10': self.g10,
            'g11': self.g11,
            'g12': self.g12,
            'g13': self.g13,

            'g20': self.g20,
            'g21': self.g21,
            'g22': self.g22,
            'g23': self.g23,

            'g30': self.g30,
            'g31': self.g31,
            'g32': self.g32,
            'g33': self.g33,
        }

    def mat(self, Coord: np.ndarray):
        return np.array([
            [self.g00(Coord), self.g01(Coord), self.g02(Coord), self.g03(Coord)],
            [self.g10(Coord), self.g11(Coord), self.g12(Coord), self.g13(Coord)],
            [self.g20(Coord), self.g21(Coord), self.g22(Coord), self.g23(Coord)],
            [self.g30(Coord), self.g31(Coord), self.g32(Coord), self.g33(Coord)],
        ])

    def dot(self, Coord, u, v):
        out = 0.
        for alpha in range(4):
            for beta in range(4):
                out += self.gij[alpha][beta](Coord) * u[alpha] * v[beta]
    
        return out

    # diagonal
    def g00(self, Coord: np.ndarray): return 0.
    def g11(self, Coord: np.ndarray): return 0.
    def g22(self, Coord: np.ndarray): return 0.
    def g33(self, Coord: np.ndarray): return 0.

    # off-diagonal
    def g01(self, Coord: np.ndarray): return 0.
    def g02(self, Coord: np.ndarray): return 0.
    def g03(self, Coord: np.ndarray): return 0.

    def g12(self, Coord: np.ndarray): return 0.
    def g13(self, Coord: np.ndarray): return 0.

    def g23(self, Coord: np.ndarray): return 0.

    # symmetric elements (DO NOT OVERRIDE)
    def g10(self, Coord: np.ndarray): return self.g01(Coord)

    def g20(self, Coord: np.ndarray): return self.g02(Coord)
    def g21(self, Coord: np.ndarray): return self.g12(Coord)

    def g30(self, Coord: np.ndarray): return self.g03(Coord)
    def g31(self, Coord: np.ndarray): return self.g13(Coord)
    def g32(self, Coord: np.ndarray): return self.g23(Coord)


################### Metric Derivatives ###################

def dg_di(metric: metric4, Coord: np.ndarray, component: str, wrt: int):
    # partial by name
    ''' wrt = 0,1,2,3 '''

    return partial_di(metric.g[component], Coord, wrt)

def dgij_dk(metric: metric4, Coord: np.ndarray, i: int, j: int, k: int):
    # partial by indices
    ''' wrt = 0,1,2,3 '''

    return partial_di(metric.gij[i][j], Coord, k)


################### Minkowski Metric ###################
# standard cartesian coordinates (t, x, y, z)

class Minkowski(metric4):
    # flat spacetime minkowski metric
    # uses geometrized units (G = c = 1)

    def __init(self):
        super.__init__()

        # for this metric, contravariant and covariant forms are identical
        self.con = True
        self.cov = True

    # Diagonal components of the metric
    def g00(self, Coord):
        return -1.0

    def g11(self, Coord):
        return 1.0

    def g22(self, Coord):
        return 1.0

    def g33(self, Coord):
        return 1.0


if __name__ == "__main__":
    x = np.pi/2.
    y = dual(np.pi/2., 1.0)

    g = Minkowski()

    coord = np.array([0., 10., x, x/2])

    print(dg_di(g, coord, 'g00', 1))

    print(dgij_dk(g, coord, 0, 0, 1))

    for i in range(4):
        for j in range(4):
            for k in range(4):

                dijk = dgij_dk(g, coord, i, j, k)

                if dijk != 0:
                    print(f'dg{i}{j}/d{k} = {dijk}')