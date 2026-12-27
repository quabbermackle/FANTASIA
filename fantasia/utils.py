import numpy as np

from fantasia.metrics.base import Metric4
from fantasia.dual import sin, cos

def four_velocity_con(g: Metric4, q_con: np.ndarray, p_cov: np.ndarray):
    # contravariant four-velocity from contravariant position q and covariant momentum p
    # u^alpha = g^{alpha,beta}(q^alpha) * p_beta

    u_con = g.raise_index(q_con, p_cov)
    
    return u_con

def four_velocity_cov(g: Metric4, q_con: np.ndarray, p_cov: np.ndarray):
    # covariant four-velocity from contravariant position q and covariant momentum p
    # u^alpha = g^{alpha,beta}(q^alpha) * p_beta

    u_con = g.raise_index(q_con, p_cov)
    u_cov = g.lower_index(q_con, u_con)
    
    return u_cov

def carter(g: Metric4, p, q, udot):
    # carter's constant, conserved for a geodesic
    # p_theta = covariant conjugate momentum, theta component
    # theta = boyer-lindquist theta position
    # a = black hole spin parameter, geometrized
    # udot = invariant mass of particle squared (dot product of 4-velocity)
    # E = energy, the t component of covariant conjugate momenta
    # L_z = orbital angular momentum in the phi direction, the phi compoment of covariant conjugate momenta

    M, a, rs, a2 = g.Param
    p_theta = p[:,2]
    theta = q[:,2]
    E = p[:,0]
    L_z = p[:,3]

    return p_theta**2 + (cos(theta) * ((a2 * (udot - E**2)) + (L_z / sin(theta))**2))
