"""
Outgoing cylindrical parallel-plate modes on an exterior EM2Da aperture.
"""
from functools import partial

import numpy as np
from numba import njit
from scipy.special import hankel1e

from .common import build_local_portprofile


def _radial_log_derivative(order, beta, radius):
    """
    Evaluate d/dr log(H_order^(1)(beta*r)) at the aperture.

    Recurring on adjacent-order ratios avoids overflow at large order or
    small argument. The exponential scaling cancels in the initial ratio.
    """
    argument = beta*radius
    ratio = hankel1e(1, argument)/hankel1e(0, argument)
    for index in range(1, order+1):
        ratio = 2*index/argument - 1/ratio
    return order/radius - beta*ratio


def _radial_fields(radius, gap, z_mid, family, m, omega, kz, epsilon, mu, beta):
    """
    Construct unnormalized Hankel aperture traces and their complex power.
    """
    z_min = z_mid - gap/2
    beta2 = beta**2

    # Reference the radial scalar amplitude to 1 at the cylinder.
    dr = _radial_log_derivative(abs(m), beta, radius)/beta2
    dphi = 1j*m/(radius*beta2)
    is_te = family == 'TE'
    if is_te:
        e_r, e_phi = 1j*omega*mu*dphi, -1j*omega*mu*dr
        h_r, h_phi = kz*dr, kz*dphi
        flux = e_phi
    else:
        e_r, e_phi = -kz*dr, -kz*dphi
        h_r, h_phi = -1j*omega*epsilon*dphi, 1j*omega*epsilon*dr
        flux = -np.conj(h_phi)
    # Both tangential field pairs have a squared sine or cosine axial
    # factor with integral b/2. Integrate the outward flux over 2*pi*r.
    power = 0.5*(2*np.pi*radius)*(gap/2)*flux

    @njit
    def electric(phi, z):
        phase = np.exp(1j*m*phi)
        z_phase = kz*(z-z_min)
        sine = np.sin(z_phase)
        return phase*np.array([e_phi*sine, 0j if is_te else np.cos(z_phase)+0j, e_r*sine])

    @njit
    def magnetic(phi, z):
        phase = np.exp(1j*m*phi)
        z_phase = kz*(z-z_min)
        cosine = np.cos(z_phase)
        return phase*np.array([h_phi*cosine, np.sin(z_phase)+0j if is_te else 0j, h_r*cosine])

    return electric, magnetic, power


def generate_portprofile(geometry, mode, parameters):
    """
    Build E/H traces on the cylinder r=geometry.a.

    Local coordinates are (phi, z) and field components are (phi, z, r).
    Geometry.b is the PEC plate spacing, centered at geometry.ctr[2].
    The signed harmonic uses the global azimuth about +z. TE and TM
    refer to the z axis, with positive axial order n. Beta is the
    cylindrical radial wave number, and kc=n*pi/b is the axial one.
    The exterior extends to larger r. The Hankel branch also represents
    the decaying modified Bessel solution below the axial cutoff.
    """
    if geometry.kind != 'radial_plate':
        raise ValueError('The radial profile requires radial_plate geometry.')
    radius, gap = geometry.a, geometry.b
    family, m, n = mode.family, mode.m, mode.n
    if not (radius > 0 and gap > 0):
        raise ValueError('The radial aperture radius and plate spacing must be positive.')
    if family not in ('TE', 'TM') or int(m) != m or int(n) != n or n < 1:
        raise ValueError('Radial parallel plates require TE/TM, integer m, and axial order n >= 1.')

    kz = int(n)*np.pi/gap
    field_factory = partial(_radial_fields, radius, gap, geometry.ctr[2],
                            family, int(m), parameters.omega, kz)
    return build_local_portprofile(geometry, mode, parameters, kz, field_factory=field_factory)
