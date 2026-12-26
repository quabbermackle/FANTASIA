import numpy as np
from matplotlib import pyplot as plt

# import FANTASY
from context import FANTASY, fantasia
from fantasia.dual import Dual, df, partial_di, sin, cos
from fantasia.metrics.base import eta, Metric4, dgcov_byName, dgcov_ijk
from fantasia.metrics.kerr_bl import Kerr_BL_sub
from fantasia.utils import four_velocity, carter

if True:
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
    N = 1000
    delta = 0.01
    omega = 5.0
    order = 2

    # original FANTASY implementation

    output = np.array(FANTASY.geodesic_integrator(N,delta,omega,q0,p0,Param,order))

    g = Kerr_BL_sub(Param)

    q = output[:,0,:]
    p = output[:,1,:]

    q_cart = np.zeros_like(q)
    q_cart[:,0] = q[:,0]
    p_cart = np.zeros_like(p)
    p_cart[:,0] = p[:,0]
    u_contra = np.zeros_like(q)
    udot = np.zeros((q.shape[0],))
    for i in range(q.shape[0]):
        q_cart[i,1] = FANTASY.CoordTrans1(Param, q[i,:])
        q_cart[i,2] = FANTASY.CoordTrans2(Param, q[i,:])
        q_cart[i,3] = FANTASY.CoordTrans3(Param, q[i,:])
        
        p_cart[i,1] = FANTASY.CoordTrans1(Param, p[i,:])
        p_cart[i,2] = FANTASY.CoordTrans2(Param, p[i,:])
        p_cart[i,3] = FANTASY.CoordTrans3(Param, p[i,:])

        u_contra[i,:] = four_velocity(g, q[i,:], p[i,:])
        udot[i] = -g.dot(q[i,:], p[i,:], p[i,:])


    fig1, ax1 = plt.subplots(1, subplot_kw={"projection": "3d"})

    # ax1.plot(q[:,1], q[:,2], q[:,3])
    ax1.plot(q_cart[:,1], q_cart[:,2], q_cart[:,3])

    # evaluate conserved quantities
    p_t = -p[:,0] # energy E
    p_phi = p[:,3]  # orbital angular momentum Lz parallel to BH spin
    C = carter(p[:,2], q[:,2], a, np.sqrt(udot), p_t, p_phi)

    # evaluate errors
    dpt = p_t - p_t[0] 
    dpphi = p_phi - p_phi[0]
    dudot = udot - udot[0] # invariant mass mu^2
    dC = C - C[0]

    figc, axc = plt.subplots(4)
    axc[0].plot(dpt)
    axc[1].plot(dpphi)
    axc[2].plot(dudot)
    axc[3].plot(dC)

    # plt.show()

    # comparison with fantasia
    g = Kerr_BL_sub(Param=np.array([M, a]))

    for i in range(4):
        for j in range(4):
            for k in range(4):

                dijk = dgcov_ijk(g, q0, i, j, k)

                if dijk != 0:
                    print(f'dg{i}{j}/d{k} = {dijk}')

if True:
    # timelike test particle
    # Kerr metric in Boyer-Lindquist coordinates
    # {t, r, theta, phi}

    # metric parameters
    M = 1. # mass
    a = 0.5 # spin
    Param = [M, a]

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
        q_cart[i,1] = FANTASY.CoordTrans1(Param, q[i,:])
        q_cart[i,2] = FANTASY.CoordTrans2(Param, q[i,:])
        q_cart[i,3] = FANTASY.CoordTrans3(Param, q[i,:])

    fig2, ax2 = plt.subplots(1, subplot_kw={"projection": "3d"})

    # ax2.plot(q[:,1], q[:,2], q[:,3])
    ax2.plot(q_cart[:,1], q_cart[:,2], q_cart[:,3])


plt.show()
