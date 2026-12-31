import numpy as np

from fantasia.dual import rank2_tensor_partials

# minkowski metric in matrix format
eta = np.diag(np.array([-1., 1., 1., 1.]))

class Metric4:
    # Generic 4d metric interface.
    # The user must be aware whether child overrides are covariant or contravariant,
    # since the Hamiltonian for geodesics in curved space uses the contravariant metric.
    # If a reference defines a covariant metric, take the matrix inverse
    # to find the contravariant form.

    def __init__(self, Param: np.ndarray = np.array([])):
        self.Param = Param
    
    # COVARIANT -----------------------------------------------------------------
    def cov(self, Coord: np.ndarray):
        return np.zeros((4,4))
    
    # CONTRAVARIANT -----------------------------------------------------------------
    # override with the actual analytic inverse
    def con(self, Coord: np.ndarray):
        return np.linalg.inv(self.cov(Coord))
        
    # TENSOR OPERATORS -----------------------------------------------------------------
    def raise_index(self, Coord: np.ndarray, u: np.ndarray):
        # raise index of vector u by contracting with the contravariant metric
        return np.einsum('ij..., ...j -> ...i', self.con(Coord), u)
    
    def lower_index(self, Coord: np.ndarray, u: np.ndarray):
        # lower index of vector u by contracting with the covariant metric
        return np.einsum('ij..., ...j -> ...i', self.cov(Coord), u)
    
    def dot_cov(self, Coord_cov: np.ndarray, u_con: np.ndarray, v_con: np.ndarray):
        # out = 0.
        # for alpha in range(4):
        #     for beta in range(4):
        #         out += self.gij_cov[alpha][beta](Coord) * u[alpha] * v[beta]
        
        dot = np.einsum('ab..., ...a, ...b -> ...', self.cov(Coord_cov), u_con, v_con)

        return dot
    
    def dot_con(self, Coord_con: np.ndarray, u_cov: np.ndarray, v_cov: np.ndarray):
        
        dot = np.einsum('ab..., ...a, ...b -> ...', self.con(Coord_con), u_cov, v_cov)

        return dot
    
    ################### Metric Derivatives ###################

    def partials_cov(self, Coord: np.ndarray):
            
        g, partials = rank2_tensor_partials(self.cov, Coord)

        return g, partials
    
    def partials_con(self, Coord: np.ndarray):
            
        g, partials = rank2_tensor_partials(self.con, Coord)

        return g, partials

################### Minkowski Metric ###################
# standard cartesian coordinates (t, x, y, z)

class Minkowski(Metric4):
    # flat spacetime minkowski metric
    # uses geometrized units (G = c = 1)

    def __init__(self):
        super(Minkowski, self).__init__(Param = np.array([]))

        # for this metric, contravariant and covariant forms are identical
        self.con = self.cov
    
    def cov(self, Coord=None):
        return eta
