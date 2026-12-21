"""
Circular PEC waveguide TE/TM with signed azimuthal harmonics.
"""
import numpy as np
from scipy.special import jn_zeros, jnp_zeros, jv, jvp

from .common import build_portprofile
from ._cylindrical import scalar_profile


def cutoff_wavenumber(family, m, n, radius):
    """
    Return the circular cutoff without compiling or normalizing fields.
    """
    if family not in ('TE', 'TM'):
        raise ValueError("Circular mode family must be TE or TM")
    if int(m) != m or int(n) != n or n < 1:
        raise ValueError("Circular indices require integer m and radial order n >= 1")
    if radius <= 0:
        raise ValueError("Circular radius must be positive")
    m, n = int(m), int(n)
    order = abs(m)
    zero = (jnp_zeros(order, n) if family == 'TE' else jn_zeros(order, n))[-1]
    return zero/radius


def generate_portprofile(geometry, mode, parameters):
    """
    Generate physical fields with angular dependence exp(i*m*theta).

    Geometry.ctr is the aperture center, axis1 defines theta=0, and axis1 cross
    axis2 defines positive rotation. M is signed and n starts at one.
    Both outward normal signs preserve this angular/electric phase frame.
    """

    family, m, n = mode.family, mode.m, mode.n
    radius = geometry.a
    frame = (geometry.ctr, geometry.ax1, geometry.ax2, geometry.norm)
    kc = cutoff_wavenumber(family, m, n, radius)
    m, n = int(m), int(n)
    order, zero = abs(m), kc*radius
    # Integral of |J_m(kc*r) exp(i*m*theta)|^2 over the disk.
    scalar_integral = np.pi*radius**2*(jvp(order, zero)**2
                        + (1-order**2/zero**2)*jv(order, zero)**2)
    profile = scalar_profile(m, kc, 1., 0., frame)
    return build_portprofile(geometry, mode, parameters, kc, profile,
                             kc**2*scalar_integral)
