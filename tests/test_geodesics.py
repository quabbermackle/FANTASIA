import numpy as np
from matplotlib import pyplot as plt

# import FANTASY
from context import FANTASY, fantasia
from fantasia.metrics.kerr_bl import Kerr_BL
from fantasia.utils import four_velocity_con, carter
from fantasia.integrators import geodesic_trajectory
from fantasia.coordinates import BoyerLindquist_to_Cartesian

if False:
    # unstable spherical null geodesic
    # Kerr metric in Boyer-Lindquist coordinates
    # {t, r, theta, phi}

    # metric parameters
    M = 1. # mass
    a = 1. # spin
    Param = [M, a]

    # initial conditions
    q0 = np.array([0., 1. + np.sqrt(3.), np.pi / 2., 0.]) # position
    p0 = np.array([-1., 0., np.sqrt(12. + 8. * np.sqrt(3.)), -1.]) # momentum

    # integrator options
    N = 500
    delta = 0.01
    omega = 10.0
    order = 2
    
    Param = np.array(Param)
    g = Kerr_BL(Param)

    # original FANTASY implementation
    output = np.array(FANTASY.geodesic_integrator(N,delta,omega,q0,p0,Param,order))
    q = output[:,0,:]
    p = output[:,1,:]

    q_cart = np.zeros_like(q)
    q_cart[:,0] = q[:,0]
    p_cart = np.zeros_like(p)
    p_cart[:,0] = p[:,0]
    u_contra = np.zeros_like(q)
    u2 = np.zeros((q.shape[0],))
    for i in range(q.shape[0]):
        q_cart[i,:] = BoyerLindquist_to_Cartesian(Param, q[i,:])
        p_cart[i,:] = BoyerLindquist_to_Cartesian(Param, p[i,:])

        u_contra[i,:] = four_velocity_con(g, q[i,:], p[i,:])
        u2[i] = g.dot_cov(q[i,:], u_contra[i,:], u_contra[i,:])

    # new fantasia implementation
    newout = geodesic_trajectory(g, N, delta, omega, q0, p0, order)
    qnew = newout[:,0,:]
    pnew = newout[:,1,:]

    newq_cart = np.zeros_like(qnew)
    newq_cart[:,0] = qnew[:,0]
    newp_cart = np.zeros_like(pnew)
    newp_cart[:,0] = pnew[:,0]
    newu_contra = np.zeros_like(qnew)
    newu2 = np.zeros((qnew.shape[0],))
    for i in range(q.shape[0]):
        newq_cart[i,:] = BoyerLindquist_to_Cartesian(Param, qnew[i,:])
        newp_cart[i,:] = BoyerLindquist_to_Cartesian(Param, pnew[i,:])

        newu_contra[i,:] = four_velocity_con(g, qnew[i,:], pnew[i,:])
        newu2[i] = g.dot_cov(qnew[i,:], newu_contra[i,:], newu_contra[i,:])

    # comparison plots
    fig1, ax1 = plt.subplots(1, subplot_kw={"projection": "3d"})

    ax1.plot(q_cart[:,1], q_cart[:,2], q_cart[:,3])
    ax1.plot(newq_cart[:,1], newq_cart[:,2], newq_cart[:,3])
    
    # for an unstable spherical null orbit, radius ideally remains constant
    # in reality, we expect an exponential increase due to integrator error
    r = q[:,1]
    dr = r - r[0]
    rerr = np.abs(dr / r)
    newr = qnew[:,1]
    newdr = newr - newr[0]
    newrerr = np.abs(newdr / newr)
    
    figr, axr = plt.subplots(1)
    
    axr.plot(rerr)
    axr.plot(newrerr)
    axr.set_yscale('log')
    
    # evaluate conserved quantities
    p_t = -p[:,0] # energy E
    newp_t = -pnew[:,0] # energy E
    p_phi = p[:,3]  # orbital angular momentum Lz parallel to BH spin
    newp_phi = pnew[:,3]  # orbital angular momentum Lz parallel to BH spin
    C = carter(g, p, q, u2) # carter constant
    newC = carter(g, pnew, qnew, newu2) # carter constant

    # evaluate errors
    dpt = p_t - p_t[0] # Energy
    dpphi = p_phi - p_phi[0] # angular momentum parallel to black hole spin
    du2 = u2 - u2[0] # invariant mass mu^2
    dC = C - C[0] # carter constant
    newdpt = newp_t - newp_t[0] # Energy
    newdpphi = newp_phi - newp_phi[0] # angular momentum parallel to black hole spin
    newdu2 = newu2 - newu2[0] # invariant mass mu^2
    newdC = newC - newC[0] # carter constant

    figc, axc = plt.subplots(4)
    axc[0].plot(dpt)
    axc[1].plot(dpphi)
    axc[2].plot(du2)
    axc[3].plot(dC)
    axc[0].plot(newdpt)
    axc[1].plot(newdpphi)
    axc[2].plot(newdu2)
    axc[3].plot(newdC)

if True:
    # timelike test particle
    # Kerr metric in Boyer-Lindquist coordinates
    # {t, r, theta, phi}

    # metric parameters
    M = 1. # mass
    a = 0.5 # spin
    Param = np.array([M, a])

    # initial conditions
    q0 = [0., 20., np.pi / 2., 0.] # position
    p0 = [-0.9764550153430405, 0., 3.8, 3.] # momentum

    # integrator options
    # N = int(5e4)
    N = 1000
    delta = 0.5
    omega = 1.0
    order = 2

    output = np.array(FANTASY.geodesic_integrator(N,delta,omega,q0,p0,Param,order))

    q = output[:,0,:]
    p = output[:,1,:]

    q_cart = np.zeros_like(q)
    q_cart[:,0] = q[:,0]
    for i in range(q.shape[0]):
        q_cart[i,:] = BoyerLindquist_to_Cartesian(Param, q[i,:])

    fig2, ax2 = plt.subplots(1, subplot_kw={"projection": "3d"})

    ax2.plot(q_cart[:,1], q_cart[:,2], q_cart[:,3])

plt.show()
