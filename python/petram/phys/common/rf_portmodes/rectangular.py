"""
Rectangular PEC waveguide TE/TM generators with physical complex E/H.
"""
import numpy as np
from numba import njit

from .common import build_portprofile


def cutoff_wavenumber(family, m, n, a, b):
    """
    Return the rectangular cutoff without compiling or normalizing fields.
    """
    if family not in ('TE', 'TM'):
        raise ValueError("Rectangular mode family must be TE or TM")
    if (int(m) != m or int(n) != n or m < 0 or n < 0
            or (m == 0 and n == 0)
            or (family == 'TM' and (m == 0 or n == 0))):
        raise ValueError("Invalid rectangular TE/TM mode indices")
    m, n = int(m), int(n)
    if a <= 0 or b <= 0:
        raise ValueError("Rectangular side lengths must be positive")
    return np.hypot(m*np.pi/a, n*np.pi/b)


def generate_portprofile(geometry, mode, parameters):
    """
    Generate compiled rectangular waveguide fields at physical positions.

    The aperture is -a/2 <= u <= a/2, -b/2 <= v <= b/2 about ctr.
    Axis1, axis2, and normal form an orthonormal frame. Either normal sign
    is supported while keeping the transverse coordinate axes and electric
    trace phase convention fixed. Axis1 cross axis2 defines the guide axis.
    TE indices are nonnegative and not both zero; TM indices are positive.
    Fields include longitudinal components and exp(i*beta*s) dependence.
    The individual outgoing mode has unit physical complex-power magnitude.
    """

    family, m, n = mode.family, mode.m, mode.n
    a, b = geometry.a, geometry.b
    frame = (geometry.ctr, geometry.ax1, geometry.ax2, geometry.norm)
    kc = cutoff_wavenumber(family, m, n, a, b)
    m, n = int(m), int(n)
    origin, axis1, axis2, normal = frame

    ku, kv = m*np.pi/a, n*np.pi/b
    kc2 = kc**2
    is_te = family == 'TE'
    if is_te:
        scalar_integral = a*b*(1. if m == 0 else .5)*(1. if n == 0 else .5)
    else:
        scalar_integral = a*b/4

    @njit
    def profile(x):
        displacement = x-origin
        u = np.dot(displacement, axis1)+a/2
        v = np.dot(displacement, axis2)+b/2
        if is_te:
            psi = np.cos(ku*u)*np.cos(kv*v)
            du = -ku*np.sin(ku*u)*np.cos(kv*v)
            dv = -kv*np.cos(ku*u)*np.sin(kv*v)
        else:
            psi = np.sin(ku*u)*np.sin(kv*v)
            du = ku*np.cos(ku*u)*np.sin(kv*v)
            dv = kv*np.sin(ku*u)*np.cos(kv*v)
        gradient = du*axis1 + dv*axis2
        return psi, gradient

    return build_portprofile(geometry, mode, parameters, kc, profile,
                             kc2*scalar_integral)
