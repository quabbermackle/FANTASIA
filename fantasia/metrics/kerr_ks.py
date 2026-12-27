import numpy as np

from fantasia.metrics.base import Metric4, eta

################### Kerr Metric ###################
# using kerr-schild coordinates (cartesian)
# (t, x, y, z)

class Kerr_KS(Metric4):
    # uses geometrized units (G = c = 1)

    def __init__(self, Param: np.ndarray):
        """
        index 0: irreducible mass M
        index 1: spin parameter a
        """
        super(Kerr_KS, self).__init__(Param)
        
        self.Param = np.array([
            Param[0], # mass M
            Param[1], # spin parameter a
            2. * Param[0], # Schwarzchild radius
            Param[1] * Param[1], # spin param squared
        ])

    def M(self):
        return self.Param[0]

    def a(self):
        return self.Param[1]
    
    def rs(self):
        return self.Param[2]
    
    def a2(self):
        return self.Param[3]

    def update_const(self, Coord: np.ndarray):
        t, x, y, z = Coord
        M, a, rs, a2 = self.Param
        z2 = z * z
        
        # radius r implicitly defined for kerr-schild coords
        R2ma2 = ((x * x) + (y * y) + z2) - a2
        r = (0.5 * (R2ma2 + ((R2ma2 * R2ma2) + (4. * a2 * z2))**0.5))**0.5
        
        # constant term of deviatiom from minkowski metric
        # in kerr-schild form, g_ab = eta_ab + f l_a l_b
        r2 = r * r
        r3 = r2 * r
        r4 = r3 * r
        f = rs * r3 / (r4 + (a2 * z2))
        
        # covariant null vector l_a
        r2pa2 = r2 + a2
        l_cov = np.array([
            1., 
            (r*x + a*y) / r2pa2, 
            (r*y - a*x) / r2pa2, 
            z / r
        ])
        
        return (r, f, l_cov)
    
    def cov(self, Coord: np.ndarray):
        # covariant metric components in kerr-schild form
        # g_ab = eta_ab + f l_a l_b
                
        r, f, l_cov = self.update_const(Coord)
        fl = f * l_cov
        
        g_ab = np.einsum('ab, a, b -> ab', eta, fl, l_cov)
        
        return g_ab    
    
    def con(self, Coord: np.ndarray):
        # contravariant metric components in kerr-schild form
        # g^ab = eta^ab - f l^a l^b
                
        r, f, l_cov = self.update_const(Coord)
        
        # contravariant null vector l^a
        # same as covariant but with negated time component
        l_con = l_cov
        l_con[0] = -1. * l_con[0]
        fl = -f * l_con
        
        g_ab = np.einsum('ab, a, b -> ab', eta, fl, l_con)
        
        return g_ab
