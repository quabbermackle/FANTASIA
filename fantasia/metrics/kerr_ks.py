import numpy as np

from fantasia.dual import dual, df, partial_di, sin, cos
from fantasia.metrics.base import metric4, eta

################### Kerr Metric ###################
# using kerr-schild coordinates (cartesian)
# (t, x, y, z)

class Kerr_KS_sub(metric4):
    # covariant metric
    # uses geometrized units (G = c = 1)

    self.con = False
    self.cov = True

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
    
    def r(self, Coord):
        # radius r implicitly defined for kerr-schild coords
        a = self.a()
        x = Coord[1]
        y = Coord[2]
        z = Coord[3]
        
        a2 = a**2
        R2ma2 = (x**2 + y**2 + z**2) - a2

        return (0.5 * (R2ma2 + (R2ma2**2 + 4*a2*(z**2))**0.5))**0.5
        
    def f(self, Coord, r = None):
        # constant term of deviatiom from minkowski metric
        # in kerr-schild form, g_ab = eta_ab + f l_a l_b
        a = self.a()
        M = self.M()
        z = Coord[3]

        if r == None:
            r = self.r(Coord)

        return 2 * M * r**3 / (r**4 + (a**2 * z**2))

    def l_sub(self, Coord, r = None):
        # covariant null vector l
        a = self.a()
        x = Coord[1]
        y = Coord[2]
        z = Coord[3]

        if r == None:
            r = self.r(Coord)

        r2pa2 = r**2 + a**2

        return np.array([
            1, 
            (r*x + a*y) / r2pa2, 
            (r*y - a*x) / r2pa2, 
            z / r
        ])

    def g_ab(self, Coord, a, b, r = None, f = None, l = None):
        # covariant metric components in kerr-schild form
        # g_ab = eta_ab + f l_a l_b
        
        if r == None:
            r = self.r(Coord)

        if f == None:
            f = self.f(Coord, r)
        
        if l == None:
            l = self.l_sub(Coord, r)

        return eta[a,b] + f*l[a]*l[b]

    # Diagonal components of the metric
    def g00(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 0, 0, r, f, l)
        
    def g11(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 1, 1, r, f, l)
    
    def g22(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 2, 2, r, f, l)

    def g33(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 3, 3, r, f, l)

    # Off-diagonal components of the metric
    def g01(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 0, 1, r, f, l)

    def g02(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 0, 2, r, f, l)

    def g03(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 0, 3, r, f, l)

    def g10(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 1, 0, r, f, l)

    def g12(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 1, 2, r, f, l)

    def g13(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 1, 3, r, f, l)

    def g20(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 2, 0, r, f, l)

    def g21(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 2, 1, r, f, l)

    def g23(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 2, 3, r, f, l)

    def g30(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 3, 0, r, f, l)

    def g31(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 3, 1, r, f, l)

    def g32(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 3, 2, r, f, l)

    # efficient matrix eval
    def mat(self, Coord: np.ndarray, r = None, f = None, l = None):
        # in kerr-schild form, g_ab = eta_ab + f l_a l_b
        
        if r == None:
            r = self.r(Coord)

        if f == None:
            f = self.f(Coord, r)
        
        if l == None:
            l = self.l_sub(Coord, r)

        out = np.zeros_like(eta)
        for a in range(4):
            for b in range(4):
                # diagonal symmetry
                if b >= a:
                    out[a,b] = eta[a,b] + f*l[a]*l[b]
                else:
                    out[a,b] = out[b,a]

        return out

class Kerr_KS_sup(metric4):
    # contravariant metric
    # uses geometrized units (G = c = 1)

    self.con = True
    self.cov = False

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
    
    def r(self, Coord):
        # radius r implicitly defined for kerr-schild coords
        a = self.a()
        x = Coord[1]
        y = Coord[2]
        z = Coord[3]
        
        a2 = a**2
        R2ma2 = (x**2 + y**2 + z**2) - a2

        return (0.5 * (R2ma2 + (R2ma2**2 + 4*a2*(z**2))**0.5))**0.5
        
    def f(self, Coord, r = None):
        # constant term of deviatiom from minkowski metric
        # in kerr-schild form, g_ab = eta_ab + f l_a l_b
        a = self.a()
        M = self.M()
        z = Coord[3]

        if r == None:
            r = self.r(Coord)

        return 2 * M * r**3 / (r**4 + (a**2 * z**2))

    def l_sup(self, Coord, r = None):
        # contravariant null vector l
        a = self.a()
        x = Coord[1]
        y = Coord[2]
        z = Coord[3]

        if r == None:
            r = self.r(Coord)

        r2pa2 = r**2 + a**2

        return np.array([
            -1, 
            (r*x + a*y) / r2pa2, 
            (r*y - a*x) / r2pa2, 
            z / r
        ])

    def g_ab(self, Coord, a, b, r = None, f = None, l = None):
        # contravariant metric components in kerr-schild form
        # g_ab = eta_ab - f l_a l_b
        
        if r == None:
            r = self.r(Coord)

        if f == None:
            f = self.f(Coord, r)
        
        if l == None:
            l = self.l_sup(Coord, r)

        return eta[a,b] - f*l[a]*l[b]

    # Diagonal components of the metric
    def g00(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 0, 0, r, f, l)
        
    def g11(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 1, 1, r, f, l)
    
    def g22(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 2, 2, r, f, l)

    def g33(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 3, 3, r, f, l)

    # Off-diagonal components of the metric
    def g01(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 0, 1, r, f, l)

    def g02(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 0, 2, r, f, l)

    def g03(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 0, 3, r, f, l)

    def g10(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 1, 0, r, f, l)

    def g12(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 1, 2, r, f, l)

    def g13(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 1, 3, r, f, l)

    def g20(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 2, 0, r, f, l)

    def g21(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 2, 1, r, f, l)

    def g23(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 2, 3, r, f, l)

    def g30(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 3, 0, r, f, l)

    def g31(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 3, 1, r, f, l)

    def g32(self, Coord, r = None, f = None, l = None):
        return self.g_ab(Coord, 3, 2, r, f, l)

    # efficient matrix eval
    def mat(self, Coord: np.ndarray, r = None, f = None, l = None):
        # in kerr-schild form, g_ab = eta_ab + f l_a l_b
        
        if r == None:
            r = self.r(Coord)

        if f == None:
            f = self.f(Coord, r)
        
        if l == None:
            l = self.l_sup(Coord, r)

        out = np.zeros_like(eta)
        for a in range(4):
            for b in range(4):
                # diagonal symmetry
                if b >= a:
                    out[a,b] = eta[a,b] - f*l[a]*l[b]
                else:
                    out[a,b] = out[b,a]

        return out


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