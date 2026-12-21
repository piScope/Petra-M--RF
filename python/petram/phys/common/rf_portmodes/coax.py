"""
Coaxial PEC TEM/TE/TM waveguide generators.
"""
import numpy as np
from numba import njit
from scipy.optimize import brentq
from scipy.special import jv, jvp, yv, yvp

from .common import build_portprofile
from ._cylindrical import scalar_profile


def cutoff_wavenumber(family, m, n, a, b):
    """
    Find the nth positive annular TE/TM cutoff, excluding the TEM zero root.

    A and b are inner and outer radii. Solve in the dimensionless variable
    kc*b; uniform material parameters do not enter these PEC eigenvalues.
    """
    if family not in ('TEM', 'TE', 'TM'):
        raise ValueError("Coaxial mode family must be TEM, TE, or TM")
    if not 0 < a < b:
        raise ValueError("Coaxial radii require 0 < a < b")
    if (int(m) != m or int(n) != n
            or (family == 'TEM' and (m != 0 or n != 0))
            or (family != 'TEM' and n < 1)):
        raise ValueError("Invalid coaxial mode indices")
    m, n = int(m), int(n)
    if family == 'TEM':
        return 0.
    order, ratio = abs(m), a/b

    def determinant(t):
        if family == 'TE':
            return jvp(order, ratio*t)*yvp(order, t)-yvp(order, ratio*t)*jvp(order, t)
        return jv(order, ratio*t)*yv(order, t)-yv(order, ratio*t)*jv(order, t)

    # Angular variation bounds kc*b from below by |m|. For m=0 start
    # strictly above zero to exclude the constant Neumann/TEM solution.
    left = max(float(order), np.finfo(float).eps**.25)
    fleft = determinant(left)
    step = np.pi/8
    roots = 0
    while True:
        right = left+step
        fright = determinant(right)
        if np.signbit(fleft) != np.signbit(fright):
            root = brentq(determinant, left, right)
            roots += 1
            if roots == n:
                return root/b
        left, fleft = right, fright


def generate_portprofile(geometry, mode, parameters):
    """
    Generate coax fields between inner radius a and outer radius b.

    TE/TM use signed azimuthal m and positive radial n. TEM uses m=n=0.
    Geometry.ctr is the common center; the angular reference matches circular.py.
    Fields are defined in the annulus, not on the axis inside the conductor.
    """

    family, m, n = mode.family, mode.m, mode.n
    a, b = geometry.a, geometry.b
    frame = (geometry.ctr, geometry.ax1, geometry.ax2, geometry.norm)
    kc = cutoff_wavenumber(family, m, n, a, b)
    m, n = int(m), int(n)
    origin, axis1, axis2, normal = frame
    if family == 'TEM':
        @njit
        def profile(x):
            displacement = x-origin
            u, v = np.dot(displacement, axis1), np.dot(displacement, axis2)
            radius2 = u*u+v*v
            if radius2 == 0:
                raise ValueError("Coaxial TEM is undefined on the axis")
            return 0., (u*axis1+v*axis2)/radius2

        return build_portprofile(geometry, mode, parameters, 0., profile,
                                 2*np.pi*np.log(b/a))

    order = abs(m)
    if family == 'TE':
        jweight, yweight = yvp(order, kc*a), -jvp(order, kc*a)
    else:
        jweight, yweight = yv(order, kc*a), -jv(order, kc*a)
    weight = np.hypot(jweight, yweight)
    jweight, yweight = jweight/weight, yweight/weight

    def radial_primitive(r):
        value = jweight*jv(order, kc*r)+yweight*yv(order, kc*r)
        derivative = jweight*jvp(order, kc*r)+yweight*yvp(order, kc*r)
        return .5*r*r*(derivative**2+(1-order**2/(kc*r)**2)*value**2)

    scalar_integral = 2*np.pi*(radial_primitive(b)-radial_primitive(a))
    profile = scalar_profile(m, kc, jweight, yweight, frame)
    return build_portprofile(geometry, mode, parameters, kc, profile,
                             kc**2*scalar_integral)
