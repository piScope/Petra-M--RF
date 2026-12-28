"""
Sample incident EM3D port fields on the loaded aperture mesh.
"""
import numpy as np

from petram.phys.common.rf_portmodes.plot_portmodes import sample_field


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


def _triangulate_aperture(mesh, selected, refinement):
    """
    Return refined vertices and triangle connectivity for the selected faces.
    """
    import mfem.ser as mfem

    vertices, triangles = [], []
    offset = 0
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

    return np.vstack(vertices), np.vstack(triangles)


def sample_incident_fields(port, mesh, refinement=4):
    """
    Return aperture vertices, triangles, and the configured incident modes.

    Each mode entry contains its label, two local tangential E phasors in
    V/m, and its individual real forward power in W. Circular and coaxial
    apertures use radial and azimuthal components. Other apertures use
    local Cartesian components sampled directly from the mode profiles.
    """
    from petram.phys.common.rf_port_geometry import port_boundary_selection
    from petram.phys.common.rf_portmodes.mode_catalog import analyze_portmodes

    if mesh is None or hasattr(mesh, 'GetComm'):
        raise ValueError('Load a serial viewer mesh to preview port excitation.')
    if port._port_mode not in port.mode_choices:
        raise ValueError('Select an analytical EM3D port mode to preview its excitation.')

    labels = port._retained_labels()
    geometry, parameters, _ = analyze_portmodes(port, mesh, labels=labels)
    amplitudes = port._incident_amplitudes()
    axes = np.column_stack((geometry.ax1, geometry.ax2))
    profiles = [port.build_mode_profile(geometry, parameters, label) for label in labels]

    selected = port_boundary_selection(port, mesh.bdr_attributes.ToList())
    vertices, triangles = _triangulate_aperture(mesh, selected, refinement)

    if geometry.kind in ('coax', 'circular'):
        cosine, sine = _cylindrical_directions(vertices, geometry)
    modes = []
    for label, amplitude, profile in zip(labels, amplitudes, profiles):
        samples = sample_field(profile.electric, vertices)
        components = (amplitude*samples) @ axes
        if geometry.kind in ('coax', 'circular'):
            u, v = components.T
            components = np.column_stack((cosine*u + sine*v, -sine*u + cosine*v))
        modes.append((label, components, abs(amplitude)**2*profile.complex_power.real))
    return vertices, triangles, modes
