import numpy as np

from fantasia.metrics.base import Metric4

# HAMILTONIAN FLOW ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def H_partials(g: Metric4, q:np.ndarray, p:np.ndarray):
    # Hamiltonian for a geodesic: H = 1/2 g^ij p_i p_j
    # partial deriv wrt q^k: dH/dq^k = 1/2 dg^ij/dq^k p_i p_j
    # partial deric wrt p_i: dH/dp_i = g^ij p_j

    gq, dgdq = g.partials_con(q)

    dHdq = 0.5 * np.einsum('ijk, i, j -> k', dgdq, p, p)
    dHdp = np.einsum('ij, j -> i', gq, p)

    return dHdp, dHdq

def phiHA(g: Metric4, delta, phase):
    ''' q1=(t1,r1,theta1,phi1), p1=(pt1,pr1,ptheta1,pphi1), q2=(t2,r2,theta2,phi2), p2=(pt2,pr2,ptheta2,pphi2) '''
    q1, p1, q2, p2 = phase

    dp2H_q2, dq1H_p1 = H_partials(g, q1, p2)

    q2_updated = q2 + delta*dp2H_q2
    p1_updated = p1 - delta*dq1H_p1

    return q1, p1_updated, q2_updated, p2

def phiHB(g: Metric4, delta, phase):
    ''' q1=(t1,r1,theta1,phi1), p1=(pt1,pr1,ptheta1,pphi1), q2=(t2,r2,theta2,phi2), p2=(pt2,pr2,ptheta2,pphi2) '''
    q1, p1, q2, p2 = phase

    dp1H_q1, dq2H_p2 = H_partials(g, q2, p1)

    q1_updated = q1 + delta*dp1H_q1    
    p2_updated = p2 - delta*dq2H_p2

    return q1_updated, p1, q2, p2_updated

def phiHC(delta, omega, phase):
    # optimal mixing for a doubled phase space
    # omega controls the strength of the coupling
    # omega = 1 is usually sufficient, increase if integrator fails

    q1, p1, q2, p2 = phase

    theta = 2.*omega*delta
    c = np.cos(theta)
    s = np.sin(theta)

    qs = q1 + q2
    qm = q1 - q2
    
    ps = p1 + p2
    pm = p1 - p2

    q1_updated = 0.5*(qs + (qm * c) + (pm * s))
    p1_updated = 0.5*(ps + (pm * c) - (qm * s))

    q2_updated = 0.5*(qs - (qm * c) - (pm * s))
    p2_updated = 0.5*(ps - (pm * c) + (qm * s))

    return q1_updated, p1_updated, q2_updated, p2_updated

# INTEGRATORS ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def strang_split(g: Metric4, delta, omega, phase):
    # 2nd order Strang splitting integrator
    # aka leapfrog applied to a doubled phase space with mixing
    half_delta = 0.5 * delta

    first_HA_step = phiHA(g, half_delta, phase)
    first_HB_step = phiHB(g, half_delta, first_HA_step)
    
    HC_step = phiHC(delta, omega, first_HB_step)
    
    second_HB_step = phiHB(g, half_delta, HC_step)
    second_HA_step = phiHA(g, half_delta, second_HB_step)

    return second_HA_step

def triple_jump_4(g: Metric4, delta, omega, phase):
    # 4th order Yoshida triple-jump integrator

    z14 = 1.3512071919596578
    z04 = -1.7024143839193155
    
    step1 = strang_split(g, delta*z14, omega, phase)
    step2 = strang_split(g, delta*z04, omega, step1)
    step3 = strang_split(g, delta*z14, omega, step2)

    return step3

def triple_jump_n(g: Metric4, delta, omega, phase, order: int = 6):
    # n-th order recursive Yoshida triple-jump integrator
    # only valid for even orders >=4, ie 4, 6, 8, etc
    
    order = int(order)

    if (order > 4) & (order % 2 == 0):

        gamma_1 = 1. / (2. - (2. ** (order / (order + 1.))))
        gamma_2 = 1. - (2. * gamma_1)
        
        l_minus_2 = order - 2
        step1 = triple_jump_n(g, delta*gamma_1, omega, phase, l_minus_2)
        step2 = triple_jump_n(g, delta*gamma_2, omega, step1, l_minus_2)
        step3 = triple_jump_n(g, delta*gamma_1, omega, step2, l_minus_2)

        return step3
    
    elif order == 4:
        return triple_jump_4(g, delta, omega, phase)
    
    else:
        raise Exception(f'Invalid integrator order "{order}". Must be even and >=4')

# GEODESICS ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

def geodesic_phase_step(g: Metric4, delta, omega, phase, order=2):

    if order == 2:
        updated_array = strang_split(g, delta, omega, phase)
    elif order == 4:
        updated_array = triple_jump_4(g, delta, omega, phase)
    else:
        updated_array = triple_jump_n(g, delta, omega, phase, order)

    return updated_array

def geodesic_trajectory(g: Metric4, N, delta, omega, q0, p0, order=2):
    q1=q0
    q2=q0
    p1=p0
    p2=p0

    result_list = [[q1,p1,q2,p2]]
    result = (q1,p1,q2,p2)

    for count, timestep in enumerate(range(N)):
        
        updated_array = geodesic_phase_step(g, delta, omega, result, order)

        result = updated_array
        result_list += [result]
        
        if not count%(N/100):
            print(f'On iteration number {count} with delta {delta}')
        
    return np.array(result_list)