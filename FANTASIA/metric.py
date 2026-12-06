import numpy as np
from dual import dual, df, partial_di, sin, cos

class metric4:
    # Generic 4d metric interface.
    # The user must be aware whether child overrides are covariant or contravariant,
    # since the Hamiltonian for geodesics in curved space uses the contravariant metric.
    # If a reference defines a covariant metric, take the matrix inverse 
    # to find the contravariant form.

    Param = np.array([])

    def __init__(self, Param: np.ndarray):
        self.Param = Param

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

    # allows looping over indices, ie g[i][j](Coord)
    gij = [
        [g00, g01, g02, g03],
        [g10, g11, g12, g13],
        [g20, g21, g22, g23],
        [g30, g31, g32, g33]
    ]

    g = {
        'g00': g00,
        'g01': g01,
        'g02': g02,
        'g03': g03,

        'g10': g10,
        'g11': g11,
        'g12': g12,
        'g13': g13,

        'g20': g20,
        'g21': g21,
        'g22': g22,
        'g23': g23,

        'g30': g30,
        'g31': g31,
        'g32': g32,
        'g33': g33,
    }

################### Metric Derivatives ###################

def dg_di(metric: metric4, Coord: np.ndarray, component: str, wrt: int):
    # partial by name
    ''' wrt = 0,1,2,3 '''

    return partial_di(metric, metric.g[component], Coord, wrt)

def dgij_dk(metric: metric4, Coord: np.ndarray, i: int, j: int, k: int):
    # partial by indices
    ''' wrt = 0,1,2,3 '''

    return partial_di(metric, metric.gij[i][j], Coord, k)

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

    print(dg_di(g, coord, 'g00', 0))

    print(dgij_dk(g, coord, 0, 0, 0))

    for i in range(4):
        for j in range(4):
            for k in range(4):

                dijk = dgij_dk(g, coord, i, j, k)

                if dijk != 0:
                    print(f'dg{i}{j}/d{k} = {dijk}')