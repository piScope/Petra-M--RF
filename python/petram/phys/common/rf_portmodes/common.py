"""
Physical fields and dispersion shared by analytical port modes.
"""
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from numba import njit, types

from petram.phys.phys_const import epsilon0, mu0


@dataclass(frozen=True)
class PortGeometry:
    """
    Aperture dimensions and an orthonormal frame at its true center.

    Kind is rect, circular, coax, or plate. A/b are rectangle side lengths,
    circle radius a, coax inner/outer radii, or plate period/gap, respectively.
    Ax1 defines theta=0 for circular/coaxial modes and the period for plates.
    Mesh-derived port frames must have ax1 cross ax2 = norm, so positive m rotates
    anticlockwise viewed from outside. Explicit frames of either handedness
    remain supported by the field evaluators.
    """

    kind: str = 'rect'
    ctr: np.ndarray = field(default_factory=lambda: np.zeros(3))
    ax1: np.ndarray = field(default_factory=lambda: np.array([1., 0., 0.]))
    ax2: np.ndarray = field(default_factory=lambda: np.array([0., 1., 0.]))
    norm: np.ndarray = field(default_factory=lambda: np.array([0., 0., 1.]))
    a: float = 25e-3
    b: float = 5e-3

    def __post_init__(self):
        """
        Copy and freeze the frame captured by compiled field evaluators.
        """
        vectors = prepare_frame(self.ctr, self.ax1, self.ax2, self.norm)
        for name, vector in zip(('ctr', 'ax1', 'ax2', 'norm'), vectors):
            object.__setattr__(self, name, vector)


@dataclass(frozen=True)
class PortMode:
    """
    BC-facing family and modal indices; m/n are plate/Fourier order for plates.
    """

    family: str = 'TE'
    m: int = 1
    n: int = 0


@dataclass(frozen=True)
class PortParameters:
    """
    Frequency and homogeneous material/external conditions shared by modes.

    Omega is angular frequency in rad/s; epsilonr/mur are relative values,
    sigma is conductivity in S/m. Floquet_phase is in radians and satisfies
    E(u+period)=exp(i*floquet_phase)*E(u) for periodic plates. It stays fixed
    while modal channels are scanned.
    Polarity is the common sign of the normalized electric and magnetic fields.
    """

    omega: float = 1.0e9 * 2 * np.pi
    epsilonr: complex = 1.
    mur: complex = 1.
    sigma: complex = 0j
    floquet_phase: float = 0.
    polarity: int = 1


@dataclass(frozen=True)
class PortProfile:
    """
    A unit physical-complex-power-magnitude outgoing mode and its inputs.

    Electric/magnetic accept physical positions in metres and return complex
    Cartesian vectors in V/m and A/m. Fields use exp(-i*omega*t), with
    exp(i*beta*s) in the outward coordinate s measured from geometry.ctr.
    Epsilon/mu are effective SI values. Complex_power is
    0.5*integral(E cross conjugate(H) dot norm), with unit magnitude.
    Its real part is time-averaged power; lossless propagating modes carry 1 W.
    """

    geometry: PortGeometry
    mode: PortMode
    parameters: PortParameters
    electric: Callable
    magnetic: Callable
    epsilon: complex
    mu: complex
    beta: complex
    kc: float
    complex_power: complex

    @property
    def indices(self):
        """
        Return the mode-label indices; TEM has no indices.
        """
        return () if self.mode.family == 'TEM' else (self.mode.m, self.mode.n)


def material_parameters(omega, epsilonr=1.0, mur=1.0, sigma=0.0):
    """
    Return effective SI permittivity and permeability for exp(-i*omega*t).
    """
    return complex(epsilon0*epsilonr + 1j*sigma/omega), complex(mu0*mur)


def outgoing_beta(omega, epsilon, mu, kc):
    """
    Select outward decay, or outward energy flux without attenuation.

    Epsilon and mu are SI values. Kc is the transverse cutoff wave number
    in inverse metres. Exact cutoff is unsupported.
    """
    beta = np.sqrt(complex(omega**2*mu*epsilon - kc**2))
    if beta == 0:
        raise ValueError("Analytical port mode at exact cutoff is not supported")
    if beta.imag < 0 or (beta.imag == 0 and (beta/mu).real < 0):
        beta = -beta
    return beta


def power_normalization(complex_power):
    """
    Return a positive real E/H scale for unit physical complex-power magnitude.
    """
    magnitude = abs(complex_power)
    if magnitude == 0:
        raise ValueError("Cannot normalize a mode with zero complex-power magnitude")
    return 1/np.sqrt(magnitude)


def prepare_frame(origin, axis1, axis2, normal):
    """
    Capture an immutable orthonormal aperture frame.
    """
    vectors = tuple(np.array(x, dtype=float) for x in (origin, axis1, axis2, normal))
    frame = np.array(vectors[1:])
    if not np.allclose(frame @ frame.T, np.eye(3), rtol=0., atol=1e-12):
        raise ValueError("Port axes and normal must form an orthonormal frame")
    for vector in vectors:
        vector.setflags(write=False)
    return vectors


def modal_admittance(family, omega, epsilon, mu, beta):
    """
    Return the tangential magnetic-to-electric admittance of an outgoing mode.
    """
    return omega*epsilon/beta if family == 'TM' else beta/(omega*mu)


def build_portprofile(geometry, mode, parameters, kc, profile, gradient_integral):
    """
    Build physical fields from a compiled transverse scalar profile/gradient.

    Profile returns (psi, grad(psi)) for TE/TM. For TEM it returns zero
    and a transverse electric shape. Gradient_integral is the aperture
    integral of the squared shape magnitude. Physical complex power includes
    one-half because the evaluators return peak field phasors.
    """
    origin, axis1, axis2, normal = (geometry.ctr, geometry.ax1,
                                   geometry.ax2, geometry.norm)
    family, omega = mode.family, parameters.omega
    epsilon, mu = material_parameters(omega, parameters.epsilonr,
                                      parameters.mur, parameters.sigma)
    orientation = 1. if np.dot(np.cross(axis1, axis2), normal) > 0 else -1.
    beta = outgoing_beta(omega, epsilon, mu, kc)
    kc2 = kc**2
    admittance = modal_admittance(family, omega, epsilon, mu, beta)
    power = .5*np.conj(admittance)*gradient_integral
    scale = parameters.polarity*power_normalization(power)
    is_te, is_tm = family == 'TE', family == 'TM'

    @njit
    def electric(x):
        psi, gradient = profile(x)
        phase = np.exp(1j*beta*np.dot(x-origin, normal))
        if is_te:
            return scale*phase*orientation*np.cross(normal, gradient)
        if is_tm:
            return scale*phase*(gradient-1j*kc2/beta*psi*normal)
        return scale*phase*gradient

    @njit
    def magnetic(x):
        psi, gradient = profile(x)
        phase = np.exp(1j*beta*np.dot(x-origin, normal))
        if is_te:
            value = orientation*(-admittance*gradient
                                 + 1j*kc2/(omega*mu)*psi*normal)
            return scale*phase*value
        return scale*phase*admittance*np.cross(normal, gradient)

    # Compile without evaluating at origin, which is outside a coax aperture.
    signature = (types.float64[::1],)
    electric.compile(signature)
    magnetic.compile(signature)
    return PortProfile(geometry=geometry, mode=mode, parameters=parameters,
                       electric=electric, magnetic=magnetic, epsilon=epsilon,
                       mu=mu, beta=beta, kc=kc, complex_power=power/abs(power))


def generate_portprofile(geometry, mode, parameters):
    """
    Generate a physical port profile from mesh/BC/physics or plotting inputs.
    """
    # Families use the shared builder; local imports avoid circular imports.
    from . import circular, coax, parallel_plate, rectangular

    generators = {'rect': rectangular.generate_portprofile,
                  'circular': circular.generate_portprofile,
                  'coax': coax.generate_portprofile,
                  'plate': parallel_plate.generate_portprofile}
    if geometry.kind not in generators:
        raise NotImplementedError(
            f"Port profile generation for geometry {geometry.kind} is not implemented")
    return generators[geometry.kind](geometry, mode, parameters)


def analyze_portgeometry(port, mesh, *, choice=None, selection=None):
    """
    Analyze current PortBC aperture settings on the supplied MFEM mesh.

    ParMesh calls are collective on the mesh communicator. The aperture kind
    comes from the PortBC choice or an explicit dialog choice. An explicit
    selection supplies the boundary attributes for one aperture of an array.
    """
    from . import geom_circular, geom_coax, geom_parallel_plate, geom_rectangular

    analyzers = {'Rect(TE10)': geom_rectangular.analyze_portgeometry,
                 'Rect(MM)': geom_rectangular.analyze_portgeometry,
                 'Parallel-plate(TEM)': geom_parallel_plate.analyze_portgeometry,
                 'Parallel-plate(MM)': geom_parallel_plate.analyze_portgeometry,
                 'Coax(TEM)': geom_coax.analyze_portgeometry,
                 'Coax(MM)': geom_coax.analyze_portgeometry,
                 'Circular(MM)': geom_circular.analyze_portgeometry}
    if choice is None:
        choice = port._panel_mode_choice()
    return analyzers[choice](port, mesh, selection=selection)
