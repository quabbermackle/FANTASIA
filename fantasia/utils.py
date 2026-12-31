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

def p_con_to_mu2(g: Metric4, q_cov: np.ndarray, p_con: np.ndarray):
    # get irreducible mass from contravariant four-momentum
    # -mu^2 = g_ij p^i p^j = g^ij p_j p_j

    mu2 = -g.dot_cov(Coord_cov=q_cov, u_con=p_con, v_con=p_con)

    return mu2

def p_cov_to_mu2(g: Metric4, q_con: np.ndarray, p_cov: np.ndarray):
    # get irreducible mass from covariant four-momentum
    # -mu^2 = g_ij p^i p^j = g^ij p_j p_j

    mu2 = -g.dot_con(Coord_con=q_con, u_cov=p_cov, v_cov=p_cov)

    return mu2

def carter(g: Metric4, q, p, mu2):
    # carter's constant, conserved for a geodesic
    # p_theta = covariant conjugate momentum, theta component
    # theta = boyer-lindquist theta position
    # a = black hole spin parameter, geometrized
    # mu2 = invariant mass of particle squared (dot product of 4-velocity)
    # E = energy, the t component of covariant conjugate momenta
    # L_z = orbital angular momentum in the phi direction, the phi compoment of covariant conjugate momenta

    M, a, rs, a2 = g.Param
    p_theta = p[:,2]
    theta = q[:,2]
    E = p[:,0]
    L_z = p[:,3]

    return p_theta**2 + (cos(theta) * ((a2 * (mu2 - E**2)) + (L_z / sin(theta))**2))
    
def errors_BoyerLindquist(g: Metric4, q_con:np.ndarray, p_cov: np.ndarray, ):
    # errors in constants of motion
    # using BL coords q_con = (t, r, theta, phi)
    # and conjugate momenta p_cov

    # evaluate conserved quantities
    p_t = -p_cov[:,0] # energy E
    p_phi = p_cov[:,3]  # orbital angular momentum Lz parallel to BH spin
    
    if (q_con.size > 4): 
        mu2 = np.zeros_like(p_t)
        for i in range(q_con.shape[0]):
            mu2[i] = p_cov_to_mu2(g=g, q_con=q_con[i,:], p_cov=p_cov[i,:])
    else:
        mu2 = p_cov_to_mu2(g=g, q_con=q_con, p_cov=p_cov)
    
    C = carter(g=g, q=q_con, p=p_cov, mu2=mu2) # carter constant
    
    # evaluate errors
    dp_t = p_t - p_t[0]
    dp_phi = p_phi - p_phi[0]
    dmu2 = mu2 - mu2[0]
    dC = C - C[0]
    
    return dp_t, dp_phi, dmu2, dC