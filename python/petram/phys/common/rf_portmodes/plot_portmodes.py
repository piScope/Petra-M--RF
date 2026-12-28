"""
Plotting utilities for RF port modes.
"""
import numpy as np

from ..rf_portmode import generate_portprofile_3d


def mode_grid(prof, u_limits, v_limits, base_shape=(33, 33)):
    """
    Build a plotting grid whose density grows with the mode-index norm.

    Scale the base interval counts by max(1, sqrt(m*m+n*n)), or by the
    corresponding plate/Fourier indices. TEM uses the base grid. Round
    upward to odd point counts so centered apertures include their axis.
    Explicit grids can still be passed directly to the plotting functions.
    """
    order = max(1., float(np.linalg.norm(prof.indices)))
    nu, nv = (1+2*int(np.ceil((size-1)*order/2)) for size in base_shape)
    return np.linspace(*u_limits, nu), np.linspace(*v_limits, nv)


def sample_field(evaluator, points):
    """
    Evaluate a scalar or vector field at each supplied point in order.
    """
    return np.array([evaluator(point) for point in points])


def sample_portmode(prof, u, v, field='E', mask=None):
    """
    Sample physical E or H on a tensor grid in the port's aperture frame.

    U and v are one-dimensional physical distances from the aperture center.
    Return physical positions and complex Cartesian vectors with shape
    (len(v), len(u), 3). A mask excludes points outside the aperture before
    evaluation, including the conductor/axis in a coaxial grid. Excluded
    values are NaN. No GUI or FEM objects are needed for sampling.
    """
    if field not in ('E', 'H'):
        raise ValueError("Field must be E or H")
    uu, vv = np.meshgrid(u, v)
    points = (prof.geometry.ctr + uu[..., None]*prof.geometry.ax1
              + vv[..., None]*prof.geometry.ax2)
    evaluator = prof.electric if field == 'E' else prof.magnetic
    if mask is None:
        values = sample_field(evaluator, points.reshape(-1, 3))
        return points, values.reshape(points.shape)
    values = np.full(points.shape, np.nan+0j)
    values[mask] = sample_field(evaluator, points[mask]).reshape(-1, 3)
    return points, values


def cylindrical_components(local, u, v):
    """
    Convert aperture-local Cartesian vectors to (radial, azimuthal, normal).

    The positive azimuth follows axis1 toward axis2, independently of the
    outward normal sign. Radial/azimuthal components are undefined at the
    axis and are represented there by NaN; the normal component is retained.
    """
    uu, vv = np.meshgrid(u, v)
    theta = np.arctan2(vv, uu)
    cosine, sine = np.cos(theta), np.sin(theta)
    radial = local[..., 0]*cosine+local[..., 1]*sine
    azimuthal = -local[..., 0]*sine+local[..., 1]*cosine
    on_axis = (uu == 0) & (vv == 0)
    return np.stack((np.where(on_axis, np.nan, radial),
                     np.where(on_axis, np.nan, azimuthal), local[..., 2]), axis=-1)


def do_plot_portmode(prof, u, v, viewer, field='E', quantity='real',
                     component=0, phase=0., mask=None, arrow_stride=None, arrows=True):
    """
    Plot a generated port profile through the caller's piScope viewer.

    Default to a real component at phase zero. Magnitude and component phase
    in radians can be selected explicitly. Quantity='complex' preserves the
    component and Cartesian arrows as phasors for a piScope WaveViewer,
    which initially shows their real parts and animates exp(-i*omega*t).
    The initial phase offset is in degrees. Components 0/1/2 select
    axis1/axis2/normal;
    3/4 select radial/azimuthal components for circular/coaxial views.
    Arrows remain Cartesian vectors on the displayed aperture. An aperture
    mask is true inside the aperture, for example for circular/coaxial modes.
    This function owns no application/session and is callable from GUI or
    test routines. It updates the viewer's current axes.

    Scalar images use every sample. Arrows are subsampled on large grids
    for readability; arrow_stride can explicitly select their spacing.
    Set arrows=False for an unobstructed scalar/phase image.
    """
    _, values = sample_portmode(prof, u, v, field, mask=mask)

    frame = np.array([prof.geometry.ax1, prof.geometry.ax2, prof.geometry.norm])
    local = values @ frame.T
    phasor = local*np.exp(1j*np.deg2rad(phase))
    vectors = phasor if quantity == 'complex' else phasor.real
    if component in (3, 4):
        index = component-3
        selected = cylindrical_components(local, u, v)[..., index]
        component_label = ('r', 'phi')[index]
    else:
        selected = local[..., component]
        component_label = ('u', 'v', 'normal')[component]
    if quantity == 'magnitude':
        scalar = np.linalg.norm(values, axis=-1)
        units = 'V/m' if field == 'E' else 'A/m'
    elif quantity == 'phase':
        scalar = np.where(abs(selected) > 0, np.angle(selected), np.nan)
        units = 'rad'
    elif quantity in ('real', 'complex'):
        scalar = selected*np.exp(1j*np.deg2rad(phase))
        if quantity == 'real':
            scalar = scalar.real
        units = 'V/m' if field == 'E' else 'A/m'
    else:
        raise ValueError("Quantity must be magnitude, phase, real, or complex")
    if mask is not None:
        scalar = np.where(mask, scalar, np.nan)
        vectors = np.where(np.asarray(mask)[..., None], vectors, np.nan)
    viewer.image(u, v, scalar, hold=False)
    # Physical limits keep uniform-mode roundoff from becoming color stripes.
    finite = scalar[np.isfinite(scalar)]
    if quantity == 'phase':
        viewer.clim(-np.pi, np.pi)
    elif finite.size:
        maximum = float(np.max(abs(finite)))
        if quantity in ('real', 'complex'):
            reference = float(np.nanmax(np.linalg.norm(values, axis=-1)))
            if maximum <= 16*np.finfo(float).eps*reference:
                # Do not magnify roundoff in a mathematically zero component.
                maximum = reference
        if maximum > 0:
            viewer.clim(0. if quantity == 'magnitude' else -maximum, maximum)
    if arrows:
        uu, vv = np.meshgrid(u, v)
        if arrow_stride is None:
            arrow_stride = max(1, int(np.ceil(max(uu.shape)/65)))
        selection = np.s_[::arrow_stride, ::arrow_stride]
        viewer.quiver(uu[selection], vv[selection], vectors[..., 0][selection],
                      vectors[..., 1][selection], hold=True)
    viewer.xlabel('u [m]')
    viewer.ylabel('v [m]')
    viewer.property(viewer.get_axes(), 'aspect', 'equal')
    label = f'{prof.mode.family}{prof.indices}' if prof.indices else prof.mode.family
    if quantity in ('real', 'complex'):
        label += f': Re({field}_{component_label})'
    elif quantity == 'phase':
        label += f': arg({field}_{component_label})'
    else:
        label += f': |{field}|'
    viewer.title(f'{label} [{units}]')
    return viewer


def plot_mode(geometry, mode, parameters, viewer=None, base_shape=(33, 33),
              quantity='real', phase=0., arrows=True, arrow_stride=None):
    """
    Generate and plot a port mode using the shared BC/physics input scheme.

    The caller owns the piScope session. If viewer is omitted, open a
    WaveViewer for the default real-component view, retaining complex images
    and Cartesian arrows for exp(-i*omega*t) animation. The initial phase
    is zero. A supplied viewer should be a WaveViewer for this view.
    Explicit magnitude/phase views use an ordinary figure and remain static.
    Use centered grids, aperture masks, and four E/H panels (r/phi for
    circular/coaxial modes, u/v otherwise). Base_shape controls grid density
    before mode-order scaling.
    """
    prof = generate_portprofile_3d(geometry, mode, parameters)
    if viewer is None:
        from ifigure.interactive import figure, waveviewer

        viewer = waveviewer(sign=-1) if quantity in ('real', 'complex') else figure()
    render_quantity = 'complex' if quantity == 'real' else quantity
    if geometry.kind in ('circular', 'coax'):
        radius = geometry.a if geometry.kind == 'circular' else geometry.b
        u, v = mode_grid(prof, (-radius, radius), (-radius, radius), base_shape)
        uu, vv = np.meshgrid(u, v)
        radius2 = uu*uu+vv*vv
        mask = radius2 <= radius**2
        if geometry.kind == 'coax':
            mask &= radius2 >= geometry.a**2
        components = (3, 4)
    else:
        u, v = mode_grid(prof, (-geometry.a/2, geometry.a/2),
                         (-geometry.b/2, geometry.b/2), base_shape)
        mask = None
        components = (0, 1)
    viewer.nsec(2, 2, sort='row')
    viewer.suptitle(f'{geometry.kind}: {mode.family}{prof.indices}, '
                    f'f={parameters.omega/(2*np.pi):g} Hz')
    for panel, (field, component) in enumerate(
            (field, component) for field in ('E', 'H') for component in components):
        viewer.isec(panel)
        do_plot_portmode(prof, u, v, viewer, field=field, quantity=render_quantity,
                         component=component, phase=phase, mask=mask,
                         arrows=arrows, arrow_stride=arrow_stride)
        viewer.cbar()
    return viewer
