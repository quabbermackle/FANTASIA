import numpy as np

# from fantasia.dual import sin, cos

c = 299792458. # speed of light, m/s
G = 6.6743015e-11 # gravitational constant, m^3 / kg*s^2

toGeom = {
    'time': c,
    'mass': G / c**2,
    'energy': G / c**4,
}

toSI = {
    'time': 1. / toGeom['time'],
    'mass': 1. / toGeom['mass'],
    'energy': 1. / toGeom['energy'],
}

def Spherical_to_Cartesian(Coord: np.ndarray):
    # NOTE: this is NOT Boyer-Lindquist! Boyer-Lindquist coordinates are oblate spheroidal, not spherical.
    
    if Coord.size > 4:
        t = Coord[:,0]
        r = Coord[:,1]
        theta = Coord[:,2]
        phi = Coord[:,3]
    else:
        t, r, theta, phi = Coord
    
    st = np.sin(theta)
    
    y = r * st * np.sin(phi)
    x = r * st * np.cos(phi)
    z = r * np.cos(theta)

    return np.block([t, x, y, z])

def BoyerLindquist_to_Cartesian(Param: np.ndarray, Coord: np.ndarray):
    # aka oblate spheroidal
    
    if Coord.size > 4:
        t = Coord[:,0]
        r = Coord[:,1]
        theta = Coord[:,2]
        phi = Coord[:,3]
    else:
        t, r, theta, phi = Coord
    
    M = Param[0]
    a = Param[1]
    ro = (r*r + a*a) ** 0.5 # oblate radius
    st = np.sin(theta)
    
    y = ro * st * np.sin(phi)
    x = ro * st * np.cos(phi)
    z = r * np.cos(theta)

    return np.block([[t], [x], [y], [z]]).T

def Cartesian_to_BoyerLindquist(Param: np.ndarray, Coord: np.ndarray):
    # aka oblate spheroidal
    
    if Coord.size > 4:
        t = Coord[:,0]
        x = Coord[:,1]
        y = Coord[:,2]
        z = Coord[:,3]
    else:
        t, x, y, z = Coord
    
    M = Param[0]
    a = Param[1]
    a2 = a * a
    z2 = z * z    
    R2ma2 = ((x*x) + (y*y) + z2) - a2

    r = (0.5 * (R2ma2 + (R2ma2**2 + (4 * a2 * z2))**0.5))**0.5
    phi = np.atan2(y, x)
    theta = np.acos(x / ((r * cos(phi)) + (a * np.sin(phi))))

    return np.block([t, r, theta, phi])
