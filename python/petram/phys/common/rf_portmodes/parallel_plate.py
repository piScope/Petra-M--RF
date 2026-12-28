"""
PEC parallel-plate modes with a translated, constant-phase periodic pair.
"""
import numpy as np
from numba import njit

from .common import build_local_portprofile


def _cutoff(family, p, gap, q):
    """
    Return the cutoff for an explicit Fourier wavenumber along the plates.
    """
    if family not in ('TEM', 'TE', 'TM'):
        raise ValueError("Parallel-plate family must be TEM, TE, or TM")
    if int(p) != p or p < 0 or (family == 'TM' and p == 0):
        raise ValueError("Invalid parallel-plate order")
    if gap <= 0:
        raise ValueError("The plate gap must be positive")
    kc = np.sqrt(q*q+(p*np.pi/gap)**2)
    if family == 'TEM' and kc != 0:
        raise ValueError("Uniform TEM requires zero plate/Fourier wave numbers")
    if family == 'TE' and kc == 0:
        raise ValueError("Zero transverse order is TEM, not TE")
    return kc


def _generate(geometry, mode, parameters, q, phase_origin, span, kc):
    """
    Build the plate profile for the requested phase reference and power measure.
    """
    gap, family, p = geometry.b, mode.family, mode.m
    if family == 'TEM':
        @njit
        def profile(u, v):
            return 0., 0., 1.

        return build_local_portprofile(geometry, mode, parameters, 0., profile, span*gap)

    kv = p*np.pi/gap
    is_te = family == 'TE'

    @njit
    def profile(u, v):
        v += gap/2
        angular = np.exp(1j*q*(u+phase_origin))
        value = np.cos(kv*v) if is_te else np.sin(kv*v)
        derivative = -kv*np.sin(kv*v) if is_te else kv*np.cos(kv*v)
        psi = angular*value
        return psi, 1j*q*psi, angular*derivative

    scalar_integral = span*gap*(1. if p == 0 else .5)
    return build_local_portprofile(geometry, mode, parameters, kc, profile,
                                   kc**2*scalar_integral)


def cutoff_wavenumber(family, p, l, period, gap, floquet_phase):
    """
    Return the plate/Fourier cutoff without compiling or normalizing fields.
    """
    if period <= 0:
        raise ValueError("The periodic cell length must be positive")
    if int(l) != l:
        raise ValueError("The Fourier order must be an integer")
    q = (floquet_phase+2*np.pi*l)/period
    return _cutoff(family, p, gap, q)


def generate_portprofile(geometry, mode, parameters):
    """
    Generate modes periodic along axis1 with PEC plates normal to axis2.

    P is the nonnegative plate order; l is a signed Fourier order.
    Floquet_phase is in radians, with E(u+period)=exp(i*phase)*E(u).
    The transverse wave number is (floquet_phase+2*pi*l)/period.
    TM requires p>=1. TE permits p=0 for nonzero transverse wave number.
    The uniform TEM choice requires p=0 and zero transverse wave number.
    The centered cell spans +/-period/2 and +/-gap/2 about geometry.ctr.
    Power normalization integrates one period times the plate gap.
    """

    period, gap = geometry.a, geometry.b
    kc = cutoff_wavenumber(mode.family, mode.m, mode.n, period, gap, parameters.floquet_phase)
    q = (parameters.floquet_phase+2*np.pi*mode.n)/period
    return _generate(geometry, mode, parameters, q, period/2, period, kc)


def generate_portprofile_2d(geometry, mode, parameters, kz):
    """
    Generate a plate mode at fixed kz with power per unit length in z.
    """
    if geometry.kind == 'periodic_line':
        return _generate_periodic_line(geometry, mode, parameters, kz)
    kc = cutoff_wavenumber_2d(mode.family, mode.m, mode.n, geometry.b, kz)
    return _generate(geometry, mode, parameters, kz, 0., 1., kc)


def cutoff_wavenumber_2d(family, p, n, gap, kz):
    """
    Return the cutoff for plate order p with fixed out-of-plane wavenumber.
    """
    if n != 0:
        raise ValueError("Use Fourier order zero with a prescribed EM2D kz")
    return _cutoff(family, p, gap, kz)


def _generate_periodic_line(geometry, mode, parameters, kz):
    """
    Generate a plane wave for one signed Floquet order across the aperture.
    """
    gap = geometry.b
    q = (parameters.floquet_phase + 2*np.pi*mode.n)/gap
    kc = cutoff_periodic_line(mode.family, mode.m, mode.n, gap, parameters.floquet_phase, kz)
    if kc == 0.:
        @njit
        def profile(u, v):
            return 0j, 1.+0j, 0j

        return build_local_portprofile(geometry, mode, parameters, kc, profile, gap)

    @njit
    def profile(u, v):
        psi = np.exp(1j*(kz*u + q*(v+gap/2)))
        return psi, 1j*kz*psi, 1j*q*psi

    return build_local_portprofile(geometry, mode, parameters, kc, profile, kc**2*gap)


def cutoff_periodic_line(family, p, n, gap, phase, kz):
    """
    Return the Fourier cutoff for the translated planar guide.
    """
    if family not in ('TE', 'TM') or p != 0 or int(n) != n:
        raise ValueError('A Floquet aperture uses TE(0,l) or TM(0,l) with signed integer order l.')
    return np.hypot(kz, (phase+2*np.pi*n)/gap)
