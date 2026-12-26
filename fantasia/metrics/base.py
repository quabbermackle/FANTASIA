import numpy as np

from fantasia.dual import Dual, partial_di, jacobian, sin, cos

# minkowski metric in matrix format
eta = np.array([
    [-1., 0., 0., 0.],
    [ 0., 1., 0., 0.],
    [ 0., 0., 1., 0.],
    [ 0., 0., 0., 1.]
])

class Metric4:
    # Generic 4d metric interface.
    # The user must be aware whether child overrides are covariant or contravariant,
    # since the Hamiltonian for geodesics in curved space uses the contravariant metric.
    # If a reference defines a covariant metric, take the matrix inverse
    # to find the contravariant form.

    def __init__(self, Param: np.ndarray = np.array([])):
        
        self.Param = Param
        self.Const = np.array([])

        # allows looping over indices, ie g[i][j](Coord)
        self.gij_cov = [
            [self.g00, self.g01, self.g02, self.g03],
            [self.g10, self.g11, self.g12, self.g13],
            [self.g20, self.g21, self.g22, self.g23],
            [self.g30, self.g31, self.g32, self.g33]
        ]
        self.gij_con = [
            [self.g00_inv, self.g01_inv, self.g02_inv, self.g03_inv],
            [self.g10_inv, self.g11_inv, self.g12_inv, self.g13_inv],
            [self.g20_inv, self.g21_inv, self.g22_inv, self.g23_inv],
            [self.g30_inv, self.g31_inv, self.g32_inv, self.g33_inv]
        ]

        self.g_cov = {
            '00': self.g00,
            '01': self.g01,
            '02': self.g02,
            '03': self.g03,

            '10': self.g10,
            '11': self.g11,
            '12': self.g12,
            '13': self.g13,

            '20': self.g20,
            '21': self.g21,
            '22': self.g22,
            '23': self.g23,

            '30': self.g30,
            '31': self.g31,
            '32': self.g32,
            '33': self.g33,
        }
        self.g_con = {
            '00': self.g00_inv,
            '01': self.g01_inv,
            '02': self.g02_inv,
            '03': self.g03_inv,

            '10': self.g10_inv,
            '11': self.g11_inv,
            '12': self.g12_inv,
            '13': self.g13_inv,

            '20': self.g20_inv,
            '21': self.g21_inv,
            '22': self.g22_inv,
            '23': self.g23_inv,

            '30': self.g30_inv,
            '31': self.g31_inv,
            '32': self.g32_inv,
            '33': self.g33_inv,
        }

    def update_const(self, Coord: np.ndarray):
        self.Const = np.array([])
        return self.Const

    def mat_cov(self, Coord: np.ndarray, Const: np.ndarray = None):
        if Const == None:
            common = self.update_const(Coord)
        else:
            common = self.Const

        return np.array([
            [self.g00(Coord, common), self.g01(Coord, common), self.g02(Coord, common), self.g03(Coord, common)],
            [self.g10(Coord, common), self.g11(Coord, common), self.g12(Coord, common), self.g13(Coord, common)],
            [self.g20(Coord, common), self.g21(Coord, common), self.g22(Coord, common), self.g23(Coord, common)],
            [self.g30(Coord, common), self.g31(Coord, common), self.g32(Coord, common), self.g33(Coord, common)],
        ])
    
    def mat_con(self, Coord: np.ndarray, Const: np.ndarray = None):
        if Const == None:
            common = self.update_const(Coord)
        else:
            common = self.Const

        return np.array([
            [self.g00_inv(Coord, common), self.g01_inv(Coord, common), self.g02_inv(Coord, common), self.g03_inv(Coord, common)],
            [self.g10_inv(Coord, common), self.g11_inv(Coord, common), self.g12_inv(Coord, common), self.g13_inv(Coord, common)],
            [self.g20_inv(Coord, common), self.g21_inv(Coord, common), self.g22_inv(Coord, common), self.g23_inv(Coord, common)],
            [self.g30_inv(Coord, common), self.g31_inv(Coord, common), self.g32_inv(Coord, common), self.g33_inv(Coord, common)],
        ])
        
    def dot_cov(self, Coord: np.ndarray, u: np.ndarray, v: np.ndarray):
        # out = 0.
        # for alpha in range(4):
        #     for beta in range(4):
        #         out += self.gij_cov[alpha][beta](Coord) * u[alpha] * v[beta]

        dot = np.einsum('ab,a,b ->', self.mat_cov(Coord), u, v)

        return dot
    
    def dot_con(self, Coord: np.ndarray, u: np.ndarray, v: np.ndarray):
        
        dot = np.einsum('ab,a,b ->', self.mat_con(Coord), u, v)

        return dot

    def jacobian_cov(self, Coord: np.ndarray):

        g, dg = jacobian(self.mat_cov, Coord)

        return g, dg

    def jacobian_con(self, Coord: np.ndarray):
        
        g, dg = jacobian(self.mat_con, Coord)

        return g, dg

    # COVARIANT -----------------------------------------------------------------
    
    # diagonal
    def g00(self, Coord: np.ndarray, Const: np.ndarray = None): return 0.
    def g11(self, Coord: np.ndarray, Const: np.ndarray = None): return 0.
    def g22(self, Coord: np.ndarray, Const: np.ndarray = None): return 0.
    def g33(self, Coord: np.ndarray, Const: np.ndarray = None): return 0.

    # off-diagonal
    def g01(self, Coord: np.ndarray, Const: np.ndarray = None): return 0.
    def g02(self, Coord: np.ndarray, Const: np.ndarray = None): return 0.
    def g03(self, Coord: np.ndarray, Const: np.ndarray = None): return 0.
    def g12(self, Coord: np.ndarray, Const: np.ndarray = None): return 0.
    def g13(self, Coord: np.ndarray, Const: np.ndarray = None): return 0.
    def g23(self, Coord: np.ndarray, Const: np.ndarray = None): return 0.

    # symmetric elements (DO NOT OVERRIDE)
    def g10(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g01(Coord, Const)
    def g20(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g02(Coord, Const)
    def g21(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g12(Coord, Const)
    def g30(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g03(Coord, Const)
    def g31(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g13(Coord, Const)
    def g32(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g23(Coord, Const)


    # CONTRAVARIANT -----------------------------------------------------------------
    # Note that these formulas only apply to diagonal metrics,
    # override with the actual analytic inverse

    # diagonal
    def g00_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return 1. / self.g_00(Coord, Const)
    def g11_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return 1. / self.g_11(Coord, Const)
    def g22_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return 1. / self.g_22(Coord, Const)
    def g33_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return 1. / self.g_33(Coord, Const)

    # off-diagonal
    def g01_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return 1. / self.g_01(Coord, Const)
    def g02_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return 1. / self.g_02(Coord, Const)
    def g03_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return 1. / self.g_03(Coord, Const)
    def g12_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return 1. / self.g_12(Coord, Const)
    def g13_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return 1. / self.g_13(Coord, Const)
    def g23_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return 1. / self.g_23(Coord, Const)

    # symmetric elements (DO NOT OVERRIDE)
    def g10_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g01_inv(Coord, Const)
    def g20_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g02_inv(Coord, Const)
    def g21_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g12_inv(Coord, Const)
    def g30_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g03_inv(Coord, Const)
    def g31_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g13_inv(Coord, Const)
    def g32_inv(self, Coord: np.ndarray, Const: np.ndarray = None): return self.g23_inv(Coord, Const)


################### Metric Derivatives ###################

def dgcov_byName(metric: Metric4, Coord: np.ndarray, component: str, wrt: int):
    # partial by name
    ''' wrt = 0,1,2,3 '''

    return partial_di(metric.g_cov[component], Coord, wrt)

def dgcon_byName(metric: Metric4, Coord: np.ndarray, component: str, wrt: int):
    # partial by name
    ''' wrt = 0,1,2,3 '''

    return partial_di(metric.g_con[component], Coord, wrt)

def dgcov_ijk(metric: Metric4, Coord: np.ndarray, i: int, j: int, k: int):
    # partial by indices
    ''' wrt = 0,1,2,3 '''

    return partial_di(metric.gij_cov[i][j], Coord, k)

def dgcon_ijk(metric: Metric4, Coord: np.ndarray, i: int, j: int, k: int):
    # partial by indices
    ''' wrt = 0,1,2,3 '''

    return partial_di(metric.gij_con[i][j], Coord, k)


################### Minkowski Metric ###################
# standard cartesian coordinates (t, x, y, z)

class Minkowski(Metric4):
    # flat spacetime minkowski metric
    # uses geometrized units (G = c = 1)

    def __init(self):
        super.__init__()

        # for this metric, contravariant and covariant forms are identical
        self.gij_con = self.gij_cov
        self.g_con = self.g_cov

    # Diagonal components of the metric
    def g00(self, Coord=None, Const=None):
        return -1.0

    def g11(self, Coord=None, Const=None):
        return 1.0

    def g22(self, Coord=None, Const=None):
        return 1.0

    def g33(self, Coord=None, Const=None):
        return 1.0

    # method overrides for analytic inverse
    def mat_con(self, Coord=None, Const=None):
        return self.mat_cov(Coord, Const)

