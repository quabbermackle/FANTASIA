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
        self.update_const(np.zeros((6,))) # update later with real coordinates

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

    # Const factor updators
    def update_r2(self, Coord):
        # r^2, a common factor
        return Coord[1] * Coord[1]
    
    def update_rsr(self, Coord):
        # rs * r, a common factor
        return self.rs() * Coord[1]

    def update_Sigma(self, Coord: np.ndarray, r2 = None):

        a2 = self.a2()
        r = Coord[1]
        theta = Coord[2]

        if r2 == None:
            r2 = r**2

        return r2 + (a2 * cos(theta)**2.)
    
    def update_Delta(self, Coord: np.ndarray, r2 = None, rsr = None):
        
        r = Coord[1]
        a2 = self.a2()
        
        if r2 == None:
            r2 = r**2
            
        if rsr == None:
            rsr = self.rs() * r
            
        return r2 - rsr + a2
    
    def update_stheta2(self, Coord: np.ndarray):
        
        theta = Coord[2]
        
        return sin(theta)**2.
    
    def update_ctheta2(self, Coord: np.ndarray):
        
        theta = Coord[2]
        
        return cos(theta)**2.
    
    def update_const(self, Coord: np.ndarray):
        
        r2 = self.update_r2(Coord)
        rsr = self.update_rsr(Coord)
        Sigma = self.update_Sigma(Coord, r2)
        Delta = self.update_Delta(Coord, r2, rsr)
        ctheta2 = self.update_ctheta2(Coord)
        stheta2 = self.update_stheta2(Coord)
        
        self.Const = np.array([
            rsr, Sigma, Delta, r2, ctheta2, stheta2
        ])
        
        return self.Const

    # Const accessors
    def rsr(self):
        return self.Const[0]
    
    def Sigma(self):
        return self.Const[1]
    
    def Delta(self):
        return self.Const[2]
    
    def r2(self):
        return self.Const[3]
    
    def ctheta2(self):
        return self.Const[4]
    
    def stheta2(self):
        return self.Const[5]

    # COVARIANT COMPONENTS ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    
    # Diagonal components of the metric
    def g00(self, Coord, update=True):

        if update:
            # refresh common factors at current coordinates
            rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)
        else:
            rsr = self.rsr()
            Sigma = self.Sigma()
            
        return -(1. - (rsr / Sigma))

    def g11(self, Coord, update=True):

        if update:
            # refresh common factors at current coordinates
            rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)
        else:
            Sigma = self.Sigma()
            Delta = self.Delta()

        return Sigma / Delta
        
    def g22(self, Coord, update=True):

        if update:
            return self.update_const(Coord)[1]
        else:
            return self.Sigma()

    def g33(self, Coord, update=True):
        
        if update:
            rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)
        else:
            rsr = self.rsr()
            Sigma = self.Sigma()
            Delta = self.Delta()
            stheta2 = self.stheta2()

        return (1. / (Delta * stheta2)) * (1. - rsr / Sigma)

    # Off-diagonal components of the metric
    def g03(self, Coord, update=True):

        a = self.a()
        
        if update:
            rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)
        else:
            rsr = self.rsr()
            Sigma = self.Sigma()
            Delta = self.Delta()

        return -(rsr * a) / (Sigma * Delta)

    # efficient matrix eval
    def mat_cov(self, Coord: np.ndarray, update=True):
        
        if update:
            self.update_const(Coord)

        m00 = self.g00(Coord, update=False)
        m11 = self.g11(Coord, update=False)
        m22 = self.g22(Coord, update=False)
        m33 = self.g33(Coord, update=False)
        m03 = self.g03(Coord, update=False)
        
        return np.array([
            [m00, 0.,  0.,  m03],
            [0.,  m11, 0.,  0.],
            [0.,  0.,  m22, 0.],
            [m03, 0.,  0.,  m33],
        ])

    # CONTRARVARIANT COMPONENTS ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    
    # Diagonal components of the metric
    def g00_inv(self, Coord, update=True):

        a2 = self.a2()

        if update:
            rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)
        else:
            r2 = self.r2()
            rsr = self.rsr()
            Sigma = self.Sigma()
            Delta = self.Delta()
            stheta2 = self.stheta2()

        return -(r2 + a2 + (rsr * a2 * stheta2) / Sigma) / Delta

    def g11_inv(self, Coord, update=True):

        a2 = self.a2()
        
        if update:
            rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)
        else:
            r2 = self.r2()
            rsr = self.rsr()
            ctheta2 = self.ctheta2()

        return (a2 - rsr + r2) / (r2 + (a2 * ctheta2))

    def g22_inv(self, Coord, update=True):

        a2 = self.a2()
        
        if update:
            rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)
        else:
            r2 = self.r2()
            ctheta2 = self.ctheta2()

        return 1. / (r2 + (a2 * ctheta2))

    def g33_inv(self, Coord, update=True):
        
        if update:
            rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)
        else:
            rsr = self.rsr()
            Sigma = self.Sigma()
            Delta = self.Delta()
            stheta2 = self.stheta2()

        return (1. / (Delta * stheta2)) * (1. - rsr / Sigma)

    # Off-diagonal components of the metric
    def g03_inv(self, Coord, update=True):

        a = self.a()

        if update:
            rsr, Sigma, Delta, r2, ctheta2, stheta2 = self.update_const(Coord)
        else:
            rsr = self.rsr()
            Sigma = self.Sigma()
            Delta = self.Delta()

        return -(rsr * a) / (Sigma * Delta)

    # efficient matrix eval
    def mat_con(self, Coord: np.ndarray, update=True):
        
        if update:
            self.update_const(Coord)

        m00 = self.g00_inv(Coord, update=False)
        m11 = self.g11_inv(Coord, update=False)
        m22 = self.g22_inv(Coord, update=False)
        m33 = self.g33_inv(Coord, update=False)
        m03 = self.g03_inv(Coord, update=False)
        
        return np.array([
            [m00, 0.,  0.,  m03],
            [0.,  m11, 0.,  0.],
            [0.,  0.,  m22, 0.],
            [m03, 0.,  0.,  m33],
        ])
