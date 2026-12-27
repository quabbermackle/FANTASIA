import numpy as np

from fantasia.metrics.base import Metric4
from fantasia.dual import sin, cos

def four_velocity(g: Metric4, q: np.ndarray, p: np.ndarray):
    # u_alpha = g_{alpha,beta}(q) * p_beta

    u = np.einsum('ab, b -> a', g.cov(q), p)
    
    return u

def carter(p_theta, theta, a, mu, E, L_z):
    # carter's constant, conserved for a geodesic
    # p_theta = covariant conjugate momentum, theta component
    # theta = boyer-lindquist theta position
    # a = black hole spin parameter, geometrized
    # mu = invariant mass of particle
    # E = energy, the t component of covariant conjugate momenta
    # L_z = orbital angular momentum in the phi direction, the phi compoment of covariant conjugate momenta

    return p_theta**2 + (cos(theta) * ((a**2 * (mu**2 - E**2)) + (L_z / sin(theta))**2))
