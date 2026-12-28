"""
Outgoing cylindrical parallel-plate modes on an exterior EM2Da aperture.
"""
from functools import partial

import numpy as np
from numba import njit
from scipy.special import hankel1e, hankel2e, jve

from .common import build_local_portprofile, material_parameters


def _radial_log_derivative(order, beta, radius, hankel=hankel1e):
    """
    Evaluate the radial logarithmic derivative of a Hankel branch.

    Recurring on adjacent-order ratios avoids overflow at large order or
    small argument. The exponential scaling cancels in the initial ratio.
    """
    argument = beta*radius
    ratio = hankel(1, argument)/hankel(0, argument)
    for index in range(1, order+1):
        ratio = 2*index/argument - 1/ratio
    return order/radius - beta*ratio


def _regular_log_derivative(order, beta, radius):
    """
    Evaluate the radial derivative ratio for the regular Bessel branch.
    """
    argument = beta*radius
    value = jve(order, argument)
    if value != 0.:
        ratio = jve(order+1, argument)/value
    else:
        # The absolute values can underflow at large order and small argument.
        # The continued fraction evaluates their ratio in that regime.
        ratio = 0j
        for index in range(order+32, order, -1):
            ratio = argument/(2*index-argument*ratio)
    return order/radius - beta*ratio


def _radial_amplitudes(radius, gap, family, m, omega, kz, outward,
                   increasing_r, propagating, epsilon, mu, beta):
    """
    Return trace coefficients and complex power before normalization.
    """
    beta2 = beta**2

    # Reference the radial scalar amplitude to 1 at the cylinder.
    if increasing_r:
        slope = _radial_log_derivative(abs(m), beta, radius)
    elif propagating:
        slope = _radial_log_derivative(abs(m), beta, radius, hankel2e)
    else:
        slope = _regular_log_derivative(abs(m), beta, radius)
    dr = slope/beta2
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
    power = 0.5*(2*np.pi*radius)*(gap/2)*outward*flux
    return e_r, e_phi, h_r, h_phi, power


def _radial_fields(radius, gap, z_mid, family, m, omega, kz, outward,
                   increasing_r, propagating, epsilon, mu, beta):
    """
    Construct unnormalized Hankel aperture traces and their complex power.
    """
    z_min = z_mid - gap/2
    is_te = family == 'TE'
    e_r, e_phi, h_r, h_phi, power = _radial_amplitudes(
        radius, gap, family, m, omega, kz, outward, increasing_r, propagating, epsilon, mu, beta)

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


def cutoff_wavenumber(family, m, n, gap):
    """
    Return the axial cutoff for a fixed signed harmonic.
    """
    if gap <= 0.:
        raise ValueError('The radial aperture plate spacing must be positive.')
    if family not in ('TE', 'TM') or int(m) != m or int(n) != n or n < 1:
        raise ValueError('Radial parallel plates require TE/TM, integer m, and axial order n >= 1.')
    return int(n)*np.pi/gap


def incident_forward_fraction(geometry, mode, omega, epsilon, mu, beta, propagating):
    """
    Return the inward real-power fraction of the normalized incident trace.
    """
    outward = -1. if geometry.norm[0] < 0. else 1.
    kz = cutoff_wavenumber(mode.family, mode.m, mode.n, geometry.b)
    *_, power = _radial_amplitudes(geometry.a, geometry.b, mode.family, mode.m, omega,
                                  kz, outward, outward < 0., propagating, epsilon, mu, beta)
    magnitude = abs(power)
    return -power.real/magnitude if np.isfinite(magnitude) and magnitude > 0. else None


def generate_portprofile(geometry, mode, parameters, *, incoming=False):
    """
    Build E/H traces on the cylinder r=geometry.a.

    Local coordinates are (phi, z) and field components are (phi, z, r).
    Geometry.b is the PEC plate spacing, centered at geometry.ctr[2].
    The signed harmonic uses the global azimuth about +z. TE and TM
    refer to the z axis, with positive axial order n. Beta is the
    cylindrical radial wave number, and kc=n*pi/b is the axial one.
    An outward +r normal uses Hankel H1 for the outgoing branch.
    An outward -r normal uses H2 for propagating inward radiation.
    Below the lossless axial cutoff the decreasing-r branch is regular
    at the axis and reduces to I for imaginary beta. The increasing-r
    branch reduces to the decaying K solution. Incoming reverses branches.
    """
    if geometry.kind != 'radial_plate':
        raise ValueError('The radial profile requires radial_plate geometry.')
    radius, gap = geometry.a, geometry.b
    family, m, n = mode.family, mode.m, mode.n
    if radius <= 0.:
        raise ValueError('The radial aperture radius must be positive.')
    kz = cutoff_wavenumber(family, m, n, gap)
    outward = -1. if geometry.norm[0] < 0. else 1.
    increasing_r = (outward > 0.) != incoming
    epsilon, mu = material_parameters(parameters.omega, parameters.epsilonr.real,
                                      parameters.mur.real)
    propagating = (parameters.omega**2*epsilon*mu).real > kz**2
    field_factory = partial(_radial_fields, radius, gap, geometry.ctr[2],
                            family, int(m), parameters.omega, kz, outward,
                            increasing_r, propagating)
    return build_local_portprofile(geometry, mode, parameters, kz, field_factory=field_factory)
