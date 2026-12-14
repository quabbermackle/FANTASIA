import numpy as np

from fantasia.dual import dual, df, partial_di, sin, cos
from fantasia.metrics.base import metric4, eta

################### Kerr Metric ###################
# using boyer-lindquist coordinates (oblate spherical)
# (t, r, theta, phi)

class Kerr_BL_sub(metric4):
    # covariant Kerr metric
    # uses geometrized units (G = c = 1)

    self.con = False
    self.cov = True

    def __init(self, Param: np.ndarray):
        """
        index 0: irreducible mass M
        index 1: spin parameter a = J/M
        """
        super.__init__(Param)

        self.Const = np.array([
            2 * self.M(), # Schwarzchild radius
            self.a()**2, # spin param squared
        ])

    def M(self):
        # irreducible mass M
        return self.Param[0]

    def a(self):
        # spin parameter a = J/M
        return self.Param[1]

    def a2(self):
        # square of the spin param
        return self.Const[1]

    def rs(self):
        # Schwarzchild radius
        return self.Const[0]

    def rsr(self, Coord):
        # rs * r, a common factor
        return self.rs() * Coord[1]

    def Delta(self, Coord: np.ndarray, r2 = None, rsr = None):

        rs = self.rs()
        a2 = self.a2()
        r = Coord[1]

        if r2 == None:
            r2 = r**2

        if rsr == None:
            rsr = self.rsr(Coord)

        return r2 - rsr + a2

    def Sigma(self, Coord: np.ndarray, r2 = None):

        a2 = self.a2()
        theta = Coord[2]

        if r2 == None:
            r2 = Coord[1]**2

        return r2 + (a2 * cos(theta)**2.)

    # Diagonal components of the metric
    def g00(self, Coord, Sigma = None, r2 = None, rsr = None):

        if rsr == None:
            rsr = self.rsr(Coord)

        if Sigma == None:
            if r2 == None:
                Sigma = self.Sigma(Coord)
            else:
                Sigma = self.Sigma(Coord, r2=r2)

        return -(1. - (rsr / Sigma))

    def g11(self, Coord, Delta = None, Sigma = None, r2 = None, rsr = None):

        if r2 == None:
            r2 = Coord[1]**2

        if rsr == None:
            rsr = self.rsr(Coord)

        if Delta == None:
            Delta = self.Delta(Coord, r2=r2, rsr=rsr)

        if Sigma == None:
            Sigma = self.Sigma(Coord, r2=r2)

        return Sigma / Delta
        
    def g22(self, Coord, Sigma = None, r2 = None):

        if (r2 == None) & (Sigma == None):
            r2 = Coord[1]**2

        if Sigma == None:
            Sigma = self.Sigma(Coord, r2=r2)

        return Sigma

    def g33(self, Coord, Delta = None, Sigma = None):

        M = self.M()
        a = self.a()

        r = Coord[1]
        theta = Coord[2]
        
        if Delta == None:
            Delta = self.Delta(Coord)

        if Sigma == None:
            Sigma = self.Sigma(Coord)

        return (1. / (Delta*sin(theta)**2.)) * (1. - 2.*self.M()*r / Sigma)

    # Off-diagonal components of the metric
    def g03(self, Coord, Delta = None, Sigma = None):

        M = self.M()
        a = self.a()

        r = Coord[1]
        theta = Coord[2]
        
        if Delta == None:
            Delta = self.Delta(Coord)

        if Sigma == None:
            Sigma = self.Sigma(Coord)

        return -(2.*M*r*a) / (Sigma*Delta)

    # efficient matrix eval
    def mat(self, Coord: np.ndarray, Delta = None, Sigma = None):
        
        if Delta == None:
            Delta = self.Delta(Coord)

        if Sigma == None:
            Sigma = self.Sigma(Coord)

        m00 = self.g00(Coord, Delta, Sigma)
        m11 = self.g11(Coord)
        m22 = self.g22(Coord)
        m33 = self.g33(Coord, Delta, Sigma)
        m03 = self.g03(Coord, Delta, Sigma)
        
        return np.array([
            [m00, 0.,  0.,  m03],
            [0.,  m11, 0.,  0.],
            [0.,  0.,  m22, 0.],
            [m03, 0.,  0.,  m33],
        ])

class Kerr_BL_sup(metric4):
    # contravariant Kerr metric
    # uses geometrized units (G = c = 1)

    self.con = True
    self.cov = False

    def __init(self, Param: np.ndarray):
        """
        index 0: irreducible mass M
        index 1: spin parameter a = J/M
        """
        super.__init__(Param)

        self.Const = np.array([
            2 * self.M(), # Schwarzchild radius
            self.a()**2, # spin param squared
        ])

    def M(self):
        # irreducible mass M
        return self.Param[0]

    def a(self):
        # spin parameter a = J/M
        return self.Param[1]

    def a2(self):
        # square of the spin param
        return self.Const[1]

    def rs(self):
        # Schwarzchild radius
        return self.Const[0]

    def Delta(self, Coord: np.ndarray):

        M = self.M()
        a2 = self.a2()

        r = Coord[1]

        return r**2. - 2.*M*r + a2

    def Sigma(self, Coord: np.ndarray):

        a2 = self.a2()

        r = Coord[1]
        theta = Coord[2]

        return r**2. + (a2 * cos(theta)**2.)

    # Diagonal components of the metric
    def g00(self, Coord, Delta = None, Sigma = None):

        M = self.M()
        a = self.a()

        r = Coord[1]
        theta = Coord[2]

        if Delta == None:
            Delta = self.Delta(Coord)

        if Sigma == None:
            Sigma = self.Sigma(Coord)

        return -(r**2. + a**2. + 2.*M*r*a**2.*sin(theta)**2. / Sigma) / Delta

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

    def g33(self, Coord, Delta = None, Sigma = None):

        M = self.M()
        a = self.a()

        r = Coord[1]
        theta = Coord[2]
        
        if Delta == None:
            Delta = self.Delta(Coord)

        if Sigma == None:
            Sigma = self.Sigma(Coord)

        return (1. / (Delta*sin(theta)**2.)) * (1. - 2.*self.M()*r / Sigma)

    # Off-diagonal components of the metric
    def g03(self, Coord, Delta = None, Sigma = None):

        M = self.M()
        a = self.a()

        r = Coord[1]
        theta = Coord[2]
        
        if Delta == None:
            Delta = self.Delta(Coord)

        if Sigma == None:
            Sigma = self.Sigma(Coord)

        return -(2.*M*r*a) / (Sigma*Delta)

    # efficient matrix eval
    def mat(self, Coord: np.ndarray, Delta = None, Sigma = None):
        
        if Delta == None:
            Delta = self.Delta(Coord)

        if Sigma == None:
            Sigma = self.Sigma(Coord)

        m00 = self.g00(Coord, Delta, Sigma)
        m11 = self.g11(Coord)
        m22 = self.g22(Coord)
        m33 = self.g33(Coord, Delta, Sigma)
        m03 = self.g03(Coord, Delta, Sigma)
        
        return np.array([
            [m00, 0.,  0.,  m03],
            [0.,  m11, 0.,  0.],
            [0.,  0.,  m22, 0.],
            [m03, 0.,  0.,  m33],
        ])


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