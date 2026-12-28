"""
Compiled cylindrical scalar profiles shared by circular and coaxial guides.
"""
import ctypes

import numpy as np
from numba import njit
from numba.extending import get_cython_function_address
from scipy.special import cython_special


# Use SciPy's real-argument Cython API directly from nopython evaluators.
# Keep these process-local pointers alive; do not cache them across processes.
_bessel_signature = ctypes.CFUNCTYPE(ctypes.c_double, ctypes.c_double,
                                    ctypes.c_double, ctypes.c_int)
_capsule_is_valid = ctypes.pythonapi.PyCapsule_IsValid
_capsule_is_valid.argtypes = [ctypes.py_object, ctypes.c_char_p]
_capsule_is_valid.restype = ctypes.c_int


def _native_bessel(name):
    """
    Check the exported C signature before binding a native function pointer.
    """
    symbol = '__pyx_fuse_1'+name
    signature = b'double (double, double, int __pyx_skip_dispatch)'
    if not _capsule_is_valid(cython_special.__pyx_capi__[symbol], signature):
        raise TypeError('Unsupported SciPy native Bessel signature: '+symbol)
    return _bessel_signature(get_cython_function_address(
        'scipy.special.cython_special', symbol))


_jv, _yv = _native_bessel('jv'), _native_bessel('yv')


@njit
def jv(order, argument):
    """
    Evaluate real-argument J through SciPy's native implementation.
    """
    return _jv(float(order), argument, 0)


@njit
def yv(order, argument):
    """
    Evaluate real-argument Y through SciPy's native implementation.
    """
    return _yv(float(order), argument, 0)


def scalar_profile(m, kc, jweight, yweight):
    """
    Generate (psi, dpsi/du, dpsi/dv) in local aperture coordinates.

    The radial function is jweight*J_abs(m) + yweight*Y_abs(m). Circular
    profiles have yweight zero and exact local limits at the axis.
    """
    order = abs(m)

    @njit
    def profile(u, v):
        radius = np.sqrt(u*u+v*v)
        if radius == 0:
            if yweight != 0:
                raise ValueError("Coaxial modes are undefined on the axis")
            psi = complex(jweight if order == 0 else 0.)
            if order == 1:
                slope = jweight*kc/2
                return psi, slope+0j, 1j*m*slope
            return psi, 0j, 0j
        argument = kc*radius
        radial = jweight*jv(order, argument)
        if order == 0:
            derivative = -jweight*jv(1, argument)
        else:
            derivative = jweight*(jv(order-1, argument)-jv(order+1, argument))/2
        if yweight != 0:
            radial += yweight*yv(order, argument)
            if order == 0:
                derivative -= yweight*yv(1, argument)
            else:
                derivative += yweight*(yv(order-1, argument)-yv(order+1, argument))/2
        angular = np.exp(1j*m*np.arctan2(v, u))
        dr = kc*derivative*angular
        dtheta = 1j*m*radial*angular/radius
        du = (u*dr - v*dtheta)/radius
        dv = (v*dr + u*dtheta)/radius
        return radial*angular, du, dv

    return profile
