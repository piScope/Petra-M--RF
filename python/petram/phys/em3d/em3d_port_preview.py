"""
Sample and animate incident EM3D port fields on the loaded aperture mesh.
"""
import numpy as np


def open_incident_viewer():
    """
    Open a WaveViewer owned by the piScope application window.
    """
    from ifigure._private.interactive_wxapp import get_topwindow, newbook
    from ifigure.widgets.wave_viewer import WaveViewer

    book = newbook(basename='port_preview')
    return get_topwindow().open_book_in_newviewer(WaveViewer, book, kwargs={'sign': -1})


def _cylindrical_directions(points, geometry):
    """
    Return cos(theta) and sin(theta) in the aperture's outward frame.
    """
    displacement = points - geometry.ctr
    u, v = displacement @ geometry.ax1, displacement @ geometry.ax2
    radius = np.hypot(u, v)
    # The axis has no unique radial direction. Use the theta=0 basis at
    # the center vertex to keep the interpolation data finite.
    scale = geometry.b if geometry.kind == 'coax' else geometry.a
    away_from_axis = radius > 16*np.finfo(float).eps*scale
    cosine = np.divide(u, radius, out=np.ones_like(u), where=away_from_axis)
    sine = np.divide(v, radius, out=np.zeros_like(v), where=away_from_axis)
    return cosine, sine


def sample_incident_fields(port, mesh, refinement=4):
    """
    Return aperture vertices, triangles, and the configured incident modes.

    Each mode entry contains its label, two local tangential E phasors in
    V/m, and its individual real forward power in W. Circular and coaxial
    apertures use radial and azimuthal components. Other apertures use
    local Cartesian components. Sampling uses the EM3D coefficient adapter.
    """
    from petram.phys.common.rf_port_geometry import port_boundary_selection
    from petram.phys.common.rf_portmodes.common import generate_portprofile
    from petram.phys.common.rf_portmodes.mode_catalog import analyze_portmodes, parse_mode_label

    if mesh is None or hasattr(mesh, 'GetComm'):
        raise ValueError('Load a serial viewer mesh to preview port excitation.')
    if port._port_mode not in port.mode_choices:
        raise ValueError('Select an analytical EM3D port mode to preview its excitation.')

    import mfem.ser as mfem
    from petram.phys.common.rf_portmode import analytical_port_coefficients

    labels = port._retained_labels()
    geometry, parameters, _ = analyze_portmodes(port, mesh, labels=labels)
    amplitudes = port._incident_amplitudes()
    cnorm = port.get_root_phys().get_coeff_norm()
    axes = np.column_stack((geometry.ax1, geometry.ax2))
    profiles = [generate_portprofile(geometry, parse_mode_label(label), parameters)
                for label in labels]
    coefficients = [analytical_port_coefficients(profile, cnorm)[0] for profile in profiles]

    selected = port_boundary_selection(port, mesh.bdr_attributes.ToList())
    vertices, triangles = [], []
    fields = [[] for label in labels]
    offset = 0
    value = mfem.Vector(3)
    for index in range(mesh.GetNBE()):
        if mesh.GetBdrAttribute(index) not in selected:
            continue
        geometry_type = mesh.GetBdrElementBaseGeometry(index)
        refined = mfem.GlobGeometryRefiner.Refine(geometry_type, refinement)
        points = refined.RefPts
        transform = mesh.GetBdrElementTransformation(index)
        xyz = mfem.DenseMatrix()
        transform.Transform(points, xyz)
        vertices.append(xyz.GetDataArray().T.copy())

        width = len(mesh.GetBdrElementVertices(index))
        faces = np.asarray(refined.RefGeoms.ToList()).reshape(-1, width) + offset
        triangles.append(faces[:, :3])
        if width == 4:
            triangles.append(faces[:, [0, 2, 3]])
        offset += points.GetNPoints()

        for parts, coeff, amplitude in zip(fields, coefficients, amplitudes):
            samples = np.empty((points.GetNPoints(), 3), dtype=complex)
            for j in range(points.GetNPoints()):
                point = points.IntPoint(j)
                transform.SetIntPoint(point)
                coeff.real.Eval(value, transform, point)
                samples[j] = value.GetDataArray()
                coeff.imag.Eval(value, transform, point)
                samples[j] += 1j*value.GetDataArray()
            parts.append((amplitude*samples) @ axes)

    vertices = np.vstack(vertices)
    if geometry.kind in ('coax', 'circular'):
        cosine, sine = _cylindrical_directions(vertices, geometry)
    modes = []
    for label, parts, amplitude, profile in zip(labels, fields, amplitudes, profiles):
        components = np.vstack(parts)
        if geometry.kind in ('coax', 'circular'):
            u, v = components.T
            components = np.column_stack((cosine*u + sine*v, -sine*u + cosine*v))
        modes.append((label, components, abs(amplitude)**2*profile.complex_power.real))
    return vertices, np.vstack(triangles), modes


def plot_incident_fields(port, fields, *, main_viewer=None, viewer=None,
                         individual=False):
    """
    Show the coherent incident E phasor in a WaveViewer.

    Run in the piScope application to copy the wire and view from its main
    model viewer. The optional individual views include each mode's real forward
    power. The source viewer's plot objects are read without changing them.
    """
    vertices, triangles, modes = fields
    wires = []
    if main_viewer is not None:
        from petram.utils import setup_figure

        for name, obj in main_viewer.get_axes().get_children():
            if name.startswith('edge') and not name.endswith('meshed'):
                wires.append((obj.getp('v').copy(), obj.getvar('idxset').copy()))

    if viewer is None:
        viewer = open_incident_viewer()

    patterns = [('Total incident E', np.sum([field for _, field, _ in modes], axis=0))]
    if individual:
        patterns.extend((f'{label} incident E ({power:.6g} W forward)', field)
                        for label, field, power in modes)

    viewer.nsec(len(patterns), 2, sort='row')
    cylindrical = port._port_mode.startswith(('Coax(', 'Circular('))
    components = ('Er', 'Eθ') if cylindrical else ('Eu', 'Ev')
    quantity = 'incident electric field' if individual else 'total incident electric field'
    heading = (f'Port {port.port_idx} {quantity} [V/m]  |  '
               f'Left: {components[0]}  ·  Right: {components[1]}')
    if individual:
        row_labels = [f'Row {row}: {label}' for row, (label, _) in enumerate(patterns, 1)]
        heading = '\n'.join([heading, *row_labels])
    for row, (_, field) in enumerate(patterns):
        limit = np.max(np.abs(field)) if cylindrical else 0.
        for axis in range(len(components)):
            viewer.isec(2*row+axis)
            viewer.solid(vertices, triangles, cz=True, cdata=field[:, axis],
                         shade='linear', hold=False)
            if wires:
                # Use the ordinary solid entry point for static wire objects.
                from ifigure.widgets.book_viewer import BookViewer
                for xyz, edges in wires:
                    BookViewer.solid(viewer, xyz, edges, facecolor='k', edgecolor='k',
                                     draw_last=True, hold=True)
            if limit > 0:
                viewer.clim(-limit, limit)
            viewer.cbar()
            if main_viewer is not None:
                setup_figure(viewer, main_viewer, view_only=True)
    viewer.suptitle(heading)
    return viewer
