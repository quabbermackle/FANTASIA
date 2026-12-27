from typing import Any

import numpy as np

from fantasia.dual import sin, cos
from fantasia.metrics.base import Metric4

################### Kerr Metric ###################
# using boyer-lindquist coordinates (oblate spherical)
# (t, r, theta, phi)

class Kerr_BL(Metric4):
    # Kerr metric - a rotating black hole
    # uses geometrized units (G = c = 1)

    def __init__(self, Param: np.ndarray):
        """
        index 0: irreducible mass M
        index 1: spin parameter a = J/M
        """
        super(Kerr_BL, self).__init__(Param)

        # parameters with no coordinate dependency
        self.Param = np.array([
            Param[0], # mass
            Param[1], # spin parameter
            2 * Param[0], # Schwarzchild radius
            Param[1]**2, # spin param squared
        ])
        
        # factors that are functions of coordinates: rsr, Delta, Sigma, r2, ct2, st2
        # these can be reused in multiple components of the metric
        self.update_const(np.zeros((4,))) # update later with real coordinates

    # Param accessors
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
    
    # common factors re-used in multiple components
    def update_const(self, Coord: np.ndarray):
        t, r, theta, phi = Coord

        a2 = self.a2()
        r2 = r * r
        rsr = self.rs() * r
        ctheta2 = cos(theta)**2.
        stheta2 = sin(theta)**2.

        Sigma = r2 + (a2 * ctheta2)
        Delta = r2 - rsr + a2
        
        return np.array([
            rsr, Sigma, Delta, r2, ctheta2, stheta2
        ])

    # COVARIANT METRIC ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    def cov(self, Coord: np.ndarray):
        
        # refresh common factors at current coordinates
        rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)

        # diagonal
        g00 = -(1. - (rsr / Sigma))
        g11 = Sigma / Delta
        g22 = Sigma
        g33 = (1. / (Delta * stheta2)) * (1. - rsr / Sigma)
        
        #off-diagonal
        g03 = -(rsr * self.a()) / (Sigma * Delta)
        
        return np.array([
            [g00, 0.,  0.,  g03],
            [0.,  g11, 0.,  0.],
            [0.,  0.,  g22, 0.],
            [g03, 0.,  0.,  g33],
        ])

    # CONTRARVARIANT METRIC ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    def con(self, Coord: np.ndarray):
        M, a, rs, a2 = self.Param
        
        # refresh common factors at current coordinates
        rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)

        # diagonal
        g00 = -(r2 + a2 + (rsr * a2 * stheta2) / Sigma) / Delta
        g11 = Delta / Sigma
        g22 = 1. / Sigma
        g33 = (1. / (Delta * stheta2)) * (1. - rsr / Sigma)
        
        # off-diagonal
        g03 = -(rsr * a) / (Sigma * Delta)
        
        return np.array([
            [g00, 0.,  0.,  g03],
            [0.,  g11, 0.,  0.],
            [0.,  0.,  g22, 0.],
            [g03, 0.,  0.,  g33],
        ])
