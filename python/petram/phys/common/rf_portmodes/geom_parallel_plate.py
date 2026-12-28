"""
Parallel-plate geometry from conducting plates and a translated Floquet pair.
"""
import numpy as np
from .common import PortGeometry
from ..rf_port_geometry import (PortGeometryIncomplete, extract_port_aperture,
                                port_rectangle, port_neighbor_faces,
                                port_boundary_assignments, _port_edges)


def analyze_portsetup(port, mesh, *, selection=None):
    """
    Return aperture geometry and its verified lateral Floquet assignment.
    """
    from petram.model import convert_sel_txt
    from petram.phys.em3d.em3d_pec import EM3D_PEC
    from petram.phys.em3d.em3d_floquet import EM3D_Floquet

    aperture = extract_port_aperture(port, mesh, selection=selection)
    center, axis_u, axis_v, a, b = port_rectangle(aperture)
    faces = port_neighbor_faces(port, mesh, aperture)
    assignments = port_boundary_assignments(port, {face['attribute'] for face in faces})
    adjacent = {}
    for face in faces:
        for edge in _port_edges(face['vertices']):
            if edge in aperture.perimeter:
                adjacent.setdefault(edge, set()).add(face['attribute'])
    sides = {(axis, sign): set() for axis in (0, 1) for sign in (-1, 1)}
    for edge in aperture.perimeter:
        midpoint = (aperture.vertices[edge[0]]+aperture.vertices[edge[1]])/2
        uv = np.array([axis_u, axis_v]) @ (midpoint-center)
        wall_distance = np.abs(np.abs(uv)-np.array([a, b])/2)
        axis = int(np.argmin(wall_distance))
        key = axis, 1 if uv[axis] > 0 else -1
        if edge not in adjacent:
            raise PortGeometryIncomplete('Neighboring boundary faces are missing from the aperture perimeter.')
        sides[key].update(adjacent[edge])
    conditions = {}
    for side, attrs in sides.items():
        nodes = {}
        for attr in attrs:
            owners = assignments[attr]
            if len(owners) != 1:
                raise ValueError(f'Boundary {attr} has ambiguous or missing boundary assignments.')
            nodes[id(owners[0])] = owners[0]
        conditions[side] = list(nodes.values())
    periodic = [side for side, nodes in conditions.items()
                if len(nodes) == 1 and isinstance(nodes[0], EM3D_Floquet)]
    if len(periodic) != 2 or periodic[0][0] != periodic[1][0]:
        raise PortGeometryIncomplete('Floquet setup incomplete: assign opposite lateral faces to one Floquet pair.')
    pair = conditions[periodic[0]][0]
    if conditions[periodic[1]][0] is not pair:
        raise ValueError('The lateral faces must belong to the same Floquet pair.')
    for side, nodes in conditions.items():
        if side not in periodic and (not nodes or any(not isinstance(node, EM3D_PEC) for node in nodes)):
            raise ValueError('The two nonperiodic sides must be assigned conducting plates (PEC).')
    source = set(convert_sel_txt(pair.src_index_txt, pair._global_ns))
    source_sides = [side for side in periodic if sides[side] <= source]
    if len(source_sides) != 1 or any(sides[side] & source for side in periodic if side not in source_sides):
        raise PortGeometryIncomplete('Floquet setup incomplete: identify one source side and one destination side.')
    src_side = source_sides[0]
    axis = src_side[0]
    ax1 = -(axis_u if axis == 0 else axis_v)*src_side[1]
    ax2 = np.cross(aperture.norm, ax1)
    period, gap = (a, b) if axis == 0 else (b, a)
    source_faces = [face for face in faces if face['attribute'] in sides[src_side]]
    dst_side = axis, -src_side[1]
    destination_faces = [face for face in faces if face['attribute'] in sides[dst_side]]
    for side, attrs in sides.items():
        expected = axis_u if side[0] == 0 else axis_v
        for face in faces:
            if face['attribute'] in attrs:
                normals = face['normals']
                if not np.allclose(np.abs(normals @ expected), 1, atol=1e-8, rtol=0):
                    raise ValueError('Parallel-plate neighboring faces must be planar and parallel to the guide axis.')
    geometry = PortGeometry(kind='plate', ctr=center, ax1=ax1, ax2=ax2,
                            norm=aperture.norm, a=period, b=gap)
    _check_translation(pair, source_faces, destination_faces, geometry, aperture.tolerance)
    return geometry, pair


def _check_translation(pair, source, destination, geometry, tolerance):
    """
    Verify congruent translated faces and their actual scalar mapping rules.
    """
    from collections import Counter

    displacement = geometry.a*geometry.ax1
    tangents = np.array([geometry.ax2, geometry.norm])
    src = np.vstack([face['coordinates'] for face in source])
    dst = np.vstack([face['coordinates'] for face in destination])
    def outline(faces):
        vertices = {v: point for face in faces for v, point in
                    zip(face['vertices'], face['coordinates'])}
        counts = Counter(edge for face in faces for edge in _port_edges(face['vertices']))
        segments = np.array([[vertices[a], vertices[b]] for (a, b), count in counts.items()
                             if count == 1])
        return (segments-geometry.ctr) @ tangents.T

    def outline_matches(first, second):
        points = np.vstack((first[:, 0], first[:, 1], first.mean(axis=1)))
        start, direction = second[:, 0], second[:, 1]-second[:, 0]
        relative = points[:, None, :]-start[None, :, :]
        fraction = np.clip(np.sum(relative*direction, axis=2)/np.sum(direction**2, axis=1), 0, 1)
        distance = np.linalg.norm(relative-fraction[:, :, None]*direction, axis=2)
        return np.max(distance.min(axis=1)) <= tolerance

    # Compare complete outlines, including holes, while allowing different
    # surface triangulations and collinear edge subdivisions.
    src_outline, dst_outline = outline(source), outline(destination)
    if (not outline_matches(src_outline, dst_outline) or
            not outline_matches(dst_outline, src_outline) or
            np.max(np.abs((src+displacement-dst[0]) @ geometry.ax1)) > tolerance):
        raise ValueError('The Floquet faces are not congruent under the lateral translation.')
    namespace = dict(pair._global_ns)
    namespace.update(pair._local_ns)
    namespace['np'] = np
    code = [compile(expression, '<port Floquet mapping>', 'eval')
            for expression in (pair.map_to_u, pair.map_to_v)]
    def mapping(point):
        x, y, z = point
        return np.array([eval(expr, namespace, {'x': x, 'y': y, 'z': z})
                         for expr in code], dtype=float)
    samples = np.vstack([face['samples'] for face in source] +
                        [face['samples']-displacement for face in destination])
    before = np.array([mapping(p) for p in samples])
    after = np.array([mapping(p+displacement) for p in samples])
    mapping_tolerance = float(pair.eval_phys_expr(pair.tol_txt, 'tol')[0])
    if not np.all(np.isfinite(before)) or not np.allclose(before, after, atol=mapping_tolerance, rtol=0):
        raise ValueError('The Floquet mapping does not identify the translated lateral faces.')
    step = np.sqrt(np.finfo(float).eps)*max(geometry.a, geometry.b)
    for point in samples:
        jacobian = np.column_stack([(mapping(point+step*t)-mapping(point-step*t))/(2*step)
                                    for t in tangents])
        singular = np.linalg.svd(jacobian, compute_uv=False)
        if singular[-1] <= 1e-8*singular[0] or singular[0] == 0:
            raise ValueError('The Floquet mapping is degenerate on the lateral faces.')


def analyze_portgeometry(port, mesh, *, selection=None):
    """
    Return plate period/gap and source-to-destination periodic direction.
    """
    return analyze_portsetup(port, mesh, selection=selection)[0]


def analyze_portgeometry_2da(port, mesh, *, selection=None):
    """
    Return the cylindrical aperture from a vertical meridional edge.
    """
    from ..rf_port_geometry import extract_radial_port_interval

    selection = port._sel_index if selection is None else selection
    z_min, z_max, radius, outward, _ = extract_radial_port_interval(mesh, selection)
    if radius <= 0.:
        raise ValueError('A radial parallel-plate port requires a positive aperture radius.')
    return PortGeometry(kind='radial_plate', ctr=(0., 0., (z_min+z_max)/2),
                        ax1=(0., 1., 0.), ax2=(0., 0., 1.), norm=(outward, 0., 0.),
                        a=radius, b=z_max-z_min)
