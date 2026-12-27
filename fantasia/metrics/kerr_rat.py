import numpy as np

from fantasia.dual import Dual
from fantasia.metrics.base import Metric4, eta

################### Kerr Metric ###################
# using rational polynomial coordinates (modified boyer lindquist)
# (t, r, chi, phi), where chi = cos(theta)

class Kerr_Rat(Metric4):
    # uses geometrized units (G = c = 1)

    def __init__(self, Param: np.ndarray):
        """
        index 0: irreducible mass M
        index 1: spin parameter a
        """
        super(Kerr_Rat, self).__init__(Param)

        self.Param = np.array([
            Param[0], # mass M
            Param[1], # spin param a
            2 * Param[0], # Schwarzchild radius rs
            Param[1] * Param[1], # spin param squared a^2
        ])

    def M(self):
        # irreducible mass M
        return self.Param[0]

    def a(self):
        # spin parameter a = J/M
        return self.Param[1]

    def rs(self):
        # Schwarzchild radius
        return self.Param[2]
    
    def a2(self):
        # square of the spin param
        return self.Param[3]
    
    def update_const(self, Coord: np.ndarray):
        t, r, chi, phi = Coord
        M, a, rs, a2 = self.Param
        
        r2 = r * r
        chi2 = chi * chi
        
        rsr = rs * r    
        Sigma = r2 + (a2 * chi2)
        rat = 1. - chi2
        fact = rsr * rat / Sigma
        
        return np.array([rsr, Sigma, rat, fact])
 
    # COVARIANT METRIC ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    def cov(self, Coord: np.ndarray):
        t, r, chi, phi = Coord
        M, a, rs, a2 = self.Param
        r2 = r * r
        
        # refresh common factors at current coordinates
        rsr, Sigma, rat, fact = self.update_const(Coord)

        # diagonal
        g00 = -(1. - (rsr / Sigma))
        g11 = Sigma / (r2 - rsr + a2)
        g22 = Sigma / rat
        g33 = rat * (r2 + a2 + (a2 * fact))
        
        #off-diagonal
        g03 = -(2. * a * fact)
        
        return np.array([
            [g00, 0.,  0.,  g03],
            [0.,  g11, 0.,  0.],
            [0.,  0.,  g22, 0.],
            [g03, 0.,  0.,  g33],
        ])

    # CONTRARVARIANT METRIC ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    def con(self, Coord: np.ndarray):
        
        # compute the covariant components
        g_cov = self.cov(Coord)
        g00 = g_cov[0,0]
        g11 = g_cov[1,1]
        g22 = g_cov[2,2]
        g33 = g_cov[3,3]
        g03 = g_cov[0,3]
        
        # analytic formulas derived via gaussian elimination for an arbitrary
        # metric with the only nonzero components off the main diagonal being
        # g03 == g30 (diagonally symmetric)
        inv00 = 1. / g00
        inv11 = 1. / g11
        inv22 = 1. / g22
        inv33 = 1. / (g33 - (g03 * g03 / g00))
        inv03 = -1. / ((g00 * g33 / g03) - g03)
        
        return np.array([
            [inv00, 0.,    0.,    inv03],
            [0.,    inv11, 0.,    0.],
            [0.,    0.,    inv22, 0.],
            [inv03, 0.,    0.,    inv33],
        ])
