import numpy as np

from .dual import dual, df, partial_di, sin, cos

class metric4:
    # Generic 4d metric interface.
    # The user must be aware whether child overrides are covariant or contravariant,
    # since the Hamiltonian for geodesics in curved space uses the contravariant metric.
    # If a reference defines a covariant metric, take the matrix inverse
    # to find the contravariant form.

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


################### Kerr Metric Components ###################

class Kerr_BL(metric4):
    # contravariant Kerr metric
    # uses geometrized units (G = c = 1)

    def __init(self, Param: np.ndarray):
        """
        index 0: irreducible mass M
        index 1: spin parameter a
        """
        super.__init__(Param)

    def M(self):
        return self.Param[0]

    def a(self):
        return self.Param[1]

    def Delta(self, Coord: np.ndarray):

        M = self.M()
        a = self.a()

        r = Coord[1]

        return r**2. - 2.*M*r + a**2.

    def rhosq(self, Coord: np.ndarray):

        a = self.a()

        r = Coord[1]
        theta = Coord[2]

        return r**2. + (a**2. * cos(theta)**2.)

    # Diagonal components of the metric
    def g00(self, Coord):

        M = self.M()
        a = self.a()

        r = Coord[1]
        theta = Coord[2]

        Delta = self.Delta(Coord)
        rhosq = self.rhosq(Coord)
        return -(r**2. + a**2. + 2.*M*r*a**2.*sin(theta)**2. / rhosq) / Delta

    def g11(self, Coord):

        M = self.M()
        a = self.a()

        r = Coord[1]
        theta = Coord[2]

        return (a**2. - 2.*M*r + r**2.) / (r**2. + a**2.*cos(theta)**2.)

    def g22(self, Coord):

        a = self.a()

        r = Coord[1]
        theta = Coord[2]

        return 1. / (r**2. + a**2.*cos(theta)**2.)

    def g33(self, Coord):

        M = self.M()
        a = self.a()

        r = Coord[1]
        theta = Coord[2]

        Delta = self.Delta(Coord)
        rhosq = self.rhosq(Coord)
        return (1. / (Delta*sin(theta)**2.)) * (1. - 2.*self.M()*r / rhosq)

    # Off-diagonal components of the metric
    def g03(self, Coord):

        M = self.M()
        a = self.a()

        r = Coord[1]
        theta = Coord[2]

        Delta = self.Delta(Coord)
        rhosq = self.rhosq(Coord)
        return -(2.*M*r*a) / (rhosq*Delta)


if __name__ == "__main__":
    x = np.pi/2.
    y = dual(np.pi/2., 1.0)

    M = 1.
    a = 1.

    g = Kerr_BL(np.array([M, a]))

    coord = np.array([0., 10., x, x/2])

    print(dg_di(g, coord, 'g00', 1))

    print(dgij_dk(g, coord, 0, 0, 1))

    for i in range(4):
        for j in range(4):
            for k in range(4):

                dijk = dgij_dk(g, coord, i, j, k)

                if dijk != 0:
                    print(f'dg{i}{j}/d{k} = {dijk}')