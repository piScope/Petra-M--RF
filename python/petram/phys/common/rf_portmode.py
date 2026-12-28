"""
Port profile conversion and MFEM coefficient adapters.
"""
from dataclasses import replace

import numpy as np
from numba import njit, types

from petram.mfem_config import use_parallel
from petram.phys.common.rf_portmodes.common import (
    PortProfile, PortProfile2D, PortProfile2Da, generate_local_portprofile,
)

if use_parallel:
    import mfem.par as mfem
else:
    import mfem.ser as mfem


def _field_in_3d(geometry, beta, field):
    """
    Adapt a local aperture evaluator to physical Cartesian positions.
    """
    if geometry.kind == 'radial_plate':
        @njit
        def evaluate(x):
            phi = np.arctan2(x[1], x[0])
            azimuthal, axial, radial = field(phi, x[2])
            cos_phi, sin_phi = np.cos(phi), np.sin(phi)
            return np.array([cos_phi*radial - sin_phi*azimuthal,
                             sin_phi*radial + cos_phi*azimuthal, axial])

        return evaluate

    origin, axis1, axis2, normal = geometry.ctr, geometry.ax1, geometry.ax2, geometry.norm

    @njit
    def evaluate(x):
        displacement = x-origin
        u, v = np.dot(displacement, axis1), np.dot(displacement, axis2)
        field_u, field_v, field_normal = field(u, v)
        phase = np.exp(1j*beta*np.dot(displacement, normal))
        return phase*(field_u*axis1 + field_v*axis2 + field_normal*normal)

    return evaluate


def _split_profile(local, normal, *, axisymmetric):
    """
    Return physical port fields split by the vector and scalar FE spaces.
    """
    geometry, beta = local.geometry, local.beta
    e_full = _field_in_3d(geometry, beta, local._electric_components)
    h_full = _field_in_3d(geometry, beta, local._magnetic_components)
    second = 2 if axisymmetric else 1
    scalar = 1 if axisymmetric else 2
    nx, ny = normal

    @njit
    def sample_point(x):
        if axisymmetric:
            return np.array([x[0], 0., x[1]])
        return np.array([x[0], x[1], 0.])

    @njit
    def electric_vector(x):
        field = e_full(sample_point(x))
        tangential = -ny*field[0] + nx*field[second]
        return np.array([-ny*tangential, nx*tangential])

    @njit
    def electric_scalar(x):
        field = e_full(sample_point(x))[scalar]
        return x[0]*field if axisymmetric else field

    @njit
    def magnetic_vector(x):
        field = h_full(sample_point(x))
        return np.array([field[0], field[second]])

    @njit
    def magnetic_scalar(x):
        return h_full(sample_point(x))[scalar]

    profile_type = PortProfile2Da if axisymmetric else PortProfile2D
    return profile_type(geometry=geometry, mode=local.mode, parameters=local.parameters,
                        electric=(electric_vector, electric_scalar),
                        magnetic=(magnetic_vector, magnetic_scalar),
                        epsilon=local.epsilon, mu=local.mu, beta=beta, kc=local.kc,
                        complex_power=local.complex_power)


def _normal_2da(geometry):
    """
    Return the outward normal in the (r, z) section.
    """
    if geometry.kind == 'radial_plate':
        return (-1. if geometry.norm[0] < 0. else 1.), 0.
    return 0., geometry.norm[2]


def _analytical_port_coefficients_2d(profile, cnorm, normal, *, axisymmetric):
    """
    Compile a vector and scalar coefficient pair for each physical field.
    """
    electric_vector, electric_scalar = profile.electric
    magnetic_vector, magnetic_scalar = profile.magnetic
    nx, ny = normal
    scale = 1j*profile.parameters.omega*cnorm

    @mfem.jit.vector(sdim=2, shape=(2,), complex=True)
    def electric_trace_vector(x):
        return electric_vector(x)

    @mfem.jit.scalar(sdim=2, complex=True)
    def electric_trace_scalar(x):
        return electric_scalar(x)

    @mfem.jit.vector(sdim=2, shape=(2,), complex=True)
    def magnetic_boundary_vector(x):
        value = scale*magnetic_scalar(x)
        # In (r,z), the cylindrical basis has the opposite ordering from (x,y,z).
        if axisymmetric:
            return x[0]*value*np.array([-ny, nx])
        return value*np.array([ny, -nx])

    @mfem.jit.scalar(sdim=2, complex=True)
    def magnetic_boundary_scalar(x):
        field = magnetic_vector(x)
        value = scale*(nx*field[1] - ny*field[0])
        return -value if axisymmetric else value

    return ((electric_trace_vector, electric_trace_scalar),
            (magnetic_boundary_vector, magnetic_boundary_scalar))


def portprofile_3d(profile):
    """
    Adapt a local profile for Cartesian full-field consumers.
    """
    electric = _field_in_3d(profile.geometry, profile.beta, profile._electric_components)
    magnetic = _field_in_3d(profile.geometry, profile.beta, profile._magnetic_components)
    # Compile without evaluating at origin, which is outside a coax aperture.
    signature = (types.float64[::1],)
    electric.compile(signature)
    magnetic.compile(signature)
    return PortProfile(geometry=profile.geometry, mode=profile.mode, parameters=profile.parameters,
                       electric=electric, magnetic=magnetic, epsilon=profile.epsilon,
                       mu=profile.mu, beta=profile.beta, kc=profile.kc,
                       complex_power=profile.complex_power)


def generate_portprofile_3d(geometry, mode, parameters):
    """
    Generate a physical profile evaluated in three spatial coordinates.
    """
    return portprofile_3d(generate_local_portprofile(geometry, mode, parameters))


def analytical_port_coefficients_3d(profile, cnorm):
    """
    Compile the EM3D tangential E and scaled H vector coefficients.
    """
    if profile.geometry.kind == 'radial_plate':
        raise ValueError('Use the EM2Da coefficient adapter for radial plates.')

    electric, magnetic = profile.electric, profile.magnetic
    normal = profile.geometry.norm.astype(complex)
    scale = 1j*profile.parameters.omega*cnorm

    @mfem.jit.vector(sdim=3, shape=(3,), complex=True)
    def electric_trace(x):
        field = electric(x)
        return field-normal*np.dot(normal, field)

    @mfem.jit.vector(sdim=3, shape=(3,), complex=True)
    def magnetic_boundary(x):
        # VectorFEBoundaryTangentLFIntegrator applies the outward n cross.
        return scale*magnetic(x)

    return electric_trace, magnetic_boundary


def generate_portprofile_2da(geometry, mode, parameters, *, incoming=False):
    """
    Generate vector E_rz and scalar r*E_phi traces with physical H fields.

    The radial profile supports an explicit incoming branch. The axial
    coefficient adapters use the outgoing profile for both directions.
    """
    if geometry.kind == 'radial_plate':
        from .rf_portmodes.radial_parallel_plate import generate_portprofile

        local = generate_portprofile(geometry, mode, parameters, incoming=incoming)
        return _split_profile(local, _normal_2da(geometry), axisymmetric=True)
    if incoming:
        raise ValueError('The incoming profile option is for radial parallel plates.')
    if geometry.kind in ('circular', 'coax'):
        if not np.allclose(geometry.norm[:2], 0.):
            raise ValueError('An axial EM2Da port requires a normal parallel to z.')
        geometry = replace(geometry, ctr=(0., 0., geometry.ctr[2]),
                           ax1=(1., 0., 0.), ax2=(0., 1., 0.))
    else:
        raise ValueError('EM2Da requires circular, coax, or radial_plate geometry.')
    local = generate_local_portprofile(geometry, mode, parameters)
    return _split_profile(local, _normal_2da(geometry), axisymmetric=True)


def analytical_port_coefficients_2da(profile, cnorm):
    """
    Return electric trace and outgoing magnetic coefficient pairs in ND/H1 order.

    The magnetic terms supply i*omega*cnorm times n cross H, with radial
    weight r for the meridional ND test and unit weight for the r*E_phi test.
    """
    return _analytical_port_coefficients_2d(
        profile, cnorm, _normal_2da(profile.geometry), axisymmetric=True)


def generate_portprofile_2d(geometry, mode, parameters, *, kz):
    """
    Generate planar parallel-plate E_xy and E_z traces at the model's kz.

    The aperture line follows geometry.ax2. Its width is geometry.b.
    Local axis1 follows global z, and power is measured per metre in z.
    """
    from .rf_portmodes.parallel_plate import generate_portprofile_2d as generate_plate_profile

    if geometry.kind not in ('plate', 'periodic_line'):
        raise ValueError('The planar port adapter requires a plate or periodic line.')
    geometry = replace(geometry, ctr=(geometry.ctr[0], geometry.ctr[1], 0.),
                       ax1=(0., 0., 1.))
    local = generate_plate_profile(geometry, mode, parameters, kz)
    return _split_profile(local, geometry.norm[:2], axisymmetric=False)


def analytical_port_coefficients_2d(profile, cnorm):
    """
    Return electric trace and outgoing magnetic coefficient pairs in ND/H1 order.

    The magnetic terms supply i*omega*cnorm times n cross H in the planar
    vector and scalar test spaces.
    """
    return _analytical_port_coefficients_2d(
        profile, cnorm, profile.geometry.norm[:2], axisymmetric=False)


# Compatibility entry point for existing callers of the EM3D adapter.
analytical_port_coefficients = analytical_port_coefficients_3d
