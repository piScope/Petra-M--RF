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
    For radial_plate, a/b are the cylindrical aperture radius and axial PEC
    gap, and ctr[2] is the gap midpoint along the global z axis.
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
class _PortProfileData:
    """
    Physical fields and metadata for a unit-complex-power-magnitude mode.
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


@dataclass(frozen=True)
class LocalPortProfile(_PortProfileData):
    """
    Electric and magnetic map a two-coordinate aperture point to two
    tangential components. Planar coordinates are (u, v) along ax1 and
    ax2. Radial coordinates are (phi, z) with tangents e_phi and e_z.
    Separate component evaluators include the normal field for conversion.
    """

    _electric_components: Callable
    _magnetic_components: Callable


@dataclass(frozen=True)
class PortProfile(_PortProfileData):
    """
    Cartesian adapter for physical positions and three-component E/H.

    Fields use exp(-i*omega*t). Straight guides include the propagation
    factor exp(i*beta*s) along the outward normal. Radial guides evaluate
    traces at the aperture radius. The real part of complex_power is
    time-averaged power in watts.
    """


@dataclass(frozen=True)
class PortProfile2D(_PortProfileData):
    """
    Planar fields with vector (x, y) and scalar z evaluators at (x, y).
    """

    electric: tuple[Callable, Callable]
    magnetic: tuple[Callable, Callable]


@dataclass(frozen=True)
class PortProfile2Da(_PortProfileData):
    """
    Axisymmetric fields with (r, z) and azimuthal evaluators at (r, z).

    The electric scalar is r*E_phi. The magnetic scalar is physical H_phi.
    """

    electric: tuple[Callable, Callable]
    magnetic: tuple[Callable, Callable]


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


def _straight_fields(geometry, mode, omega, epsilon, mu, kc, beta,
                     profile, gradient_integral):
    """
    Construct unnormalized straight-guide fields and their complex power.
    """
    family = mode.family
    orientation = 1. if np.dot(np.cross(geometry.ax1, geometry.ax2), geometry.norm) > 0 else -1.
    kc2 = kc**2
    admittance = modal_admittance(family, omega, epsilon, mu, beta)
    power = .5*np.conj(admittance)*gradient_integral
    is_te, is_tm = family == 'TE', family == 'TM'

    @njit
    def electric(u, v):
        psi, du, dv = profile(u, v)
        if is_te:
            return np.array([-dv, du, 0j])
        if is_tm:
            return np.array([du, dv, -1j*kc2/beta*psi])
        return np.array([du, dv, 0j])

    @njit
    def magnetic(u, v):
        psi, du, dv = profile(u, v)
        if is_te:
            return orientation*np.array([-admittance*du, -admittance*dv,
                                         1j*kc2/(omega*mu)*psi])
        return orientation*admittance*np.array([-dv, du, 0j])

    return electric, magnetic, power


def build_local_portprofile(geometry, mode, parameters, kc, profile=None, gradient_integral=None,
                      *, field_factory=None):
    """
    Build and normalize outgoing fields for a port aperture.

    The returned E/H functions take two aperture coordinates and return
    two tangential components. For a straight guide, profile(u, v) supplies
    (psi, dpsi/du, dpsi/dv) for TE/TM, or zero and the two electric shape
    components for TEM. Gradient_integral is the aperture integral of the
    squared shape magnitude. A different guide can supply a field_factory
    producing local field components and their unnormalized complex power.
    """
    omega = parameters.omega
    epsilon, mu = material_parameters(omega, parameters.epsilonr,
                                      parameters.mur, parameters.sigma)
    beta = outgoing_beta(omega, epsilon, mu, kc)
    if field_factory is None:
        e_raw, h_raw, power = _straight_fields(geometry, mode, omega, epsilon, mu, kc, beta,
                                               profile, gradient_integral)
    else:
        e_raw, h_raw, power = field_factory(epsilon, mu, beta)
    scale = parameters.polarity*power_normalization(power)

    @njit
    def electric_components(u, v):
        return scale*e_raw(u, v)

    @njit
    def magnetic_components(u, v):
        return scale*h_raw(u, v)

    @njit
    def electric(point):
        return electric_components(point[0], point[1])[:2].copy()

    @njit
    def magnetic(point):
        return magnetic_components(point[0], point[1])[:2].copy()

    signature = (types.float64[::1],)
    electric.compile(signature)
    magnetic.compile(signature)
    return LocalPortProfile(geometry=geometry, mode=mode, parameters=parameters,
                            electric=electric, magnetic=magnetic, epsilon=epsilon,
                            mu=mu, beta=beta, kc=kc, complex_power=power/abs(power),
                            _electric_components=electric_components,
                            _magnetic_components=magnetic_components)


def generate_local_portprofile(geometry, mode, parameters):
    """
    Generate two tangential components in aperture-local coordinates.
    """
    # Families use the shared builder; local imports avoid circular imports.
    from . import circular, coax, parallel_plate, radial_parallel_plate, rectangular

    generators = {'rect': rectangular.generate_portprofile,
                  'circular': circular.generate_portprofile,
                  'coax': coax.generate_portprofile,
                  'plate': parallel_plate.generate_portprofile,
                  'radial_plate': radial_parallel_plate.generate_portprofile}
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
