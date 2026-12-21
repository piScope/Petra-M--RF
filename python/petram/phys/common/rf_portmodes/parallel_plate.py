"""
PEC parallel-plate modes with a translated, constant-phase periodic pair.
"""
import numpy as np
from numba import njit

from .common import build_portprofile


def cutoff_wavenumber(family, p, l, period, gap, floquet_phase):
    """
    Return the plate/Fourier cutoff without compiling or normalizing fields.
    """
    if family not in ('TEM', 'TE', 'TM'):
        raise ValueError("Parallel-plate family must be TEM, TE, or TM")
    if int(p) != p or int(l) != l or p < 0 or (family == 'TM' and p == 0):
        raise ValueError("Invalid parallel-plate mode indices")
    if period <= 0 or gap <= 0:
        raise ValueError("Period and plate gap must be positive")
    p, l = int(p), int(l)
    q, kv = (floquet_phase+2*np.pi*l)/period, p*np.pi/gap
    kc2 = q*q+kv*kv
    if family == 'TEM' and kc2 != 0:
        raise ValueError("Uniform TEM requires zero plate/Fourier wave numbers")
    if family == 'TE' and kc2 == 0:
        raise ValueError("Zero transverse order is TEM, not TE")
    return np.sqrt(kc2)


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

    family, p, l = mode.family, mode.m, mode.n
    period, gap = geometry.a, geometry.b
    floquet_phase = parameters.floquet_phase
    frame = (geometry.ctr, geometry.ax1, geometry.ax2, geometry.norm)
    kc = cutoff_wavenumber(family, p, l, period, gap, floquet_phase)
    p, l = int(p), int(l)
    q, kv = (floquet_phase+2*np.pi*l)/period, p*np.pi/gap
    kc2 = kc**2
    origin, axis1, axis2, normal = frame
    if family == 'TEM':
        @njit
        def profile(x):
            return 0., axis2.copy()

        return build_portprofile(geometry, mode, parameters, 0., profile,
                                 period*gap)

    is_te = family == 'TE'

    @njit
    def profile(x):
        displacement = x-origin
        u = np.dot(displacement, axis1)+period/2
        v = np.dot(displacement, axis2)+gap/2
        angular = np.exp(1j*q*u)
        value = np.cos(kv*v) if is_te else np.sin(kv*v)
        derivative = -kv*np.sin(kv*v) if is_te else kv*np.cos(kv*v)
        gradient = angular*(1j*q*value*axis1+derivative*axis2)
        return angular*value, gradient

    scalar_integral = period*gap*(1. if p == 0 else .5)
    return build_portprofile(geometry, mode, parameters, kc,
                             profile, kc2*scalar_integral)
