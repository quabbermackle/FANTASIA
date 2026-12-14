import numpy as np

from .metric import metric4

def four_velocity(g: metric4, q: np.ndarray, p: np.ndarray):

    u = np.zeros_like(q)
    for alpha in range(4):
        for beta in range(4):
            u[alpha] += g.gij[alpha][beta](q) * p[beta]
    
    return u

def carter(p_theta, theta, a, mu, E, L_z):
    # carter's constant, conserved for a geodesic
    # p_theta = covariant conjugate momentum, theta component
    # theta = boyer-lindquist theta position
    # a = black hole spin parameter, geometrized
    # mu = invariant mass of particle
    # E = energy, the t component of covariant conjugate momenta
    # L_z = orbital angular momentum in the phi direction, the phi compoment of covariant conjugate momenta

    return p_theta**2 + (np.cos(theta) * ((a**2 * (mu**2 - E**2)) + (L_z / np.sin(theta))**2))
