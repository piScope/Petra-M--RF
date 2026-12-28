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


def analyze_portsetup_2d(port, mesh, *, selection=None):
    """
    Return straight planar aperture geometry and its signed Floquet phase.
    """
    from ..rf_port_geometry import _port_collect, mfem
    from petram.model import convert_sel_txt
    from petram.phys.em2d.em2d_floquet import EM2D_Floquet
    from petram.phys.em2d.em2d_pec import EM2D_PEC

    selection = set(port._sel_index if selection is None else selection)

    def aperture_edges():
        records = []
        for index in range(mesh.GetNBE()):
            if mesh.GetBdrAttribute(index) not in selection:
                continue
            if mesh.GetFaceElements(mesh.GetBdrElementFaceIndex(index))[1] >= 0:
                raise ValueError('Planar ports require an exterior aperture.')
            edge = np.array([mesh.GetVertexArray(v) for v in mesh.GetBdrElementVertices(index)])
            transform = mesh.GetBdrElementTransformation(index)
            rule = mfem.IntRules.Get(mfem.Geometry.SEGMENT, max(2, 2*transform.Order()+2))
            samples = [np.array(transform.Transform(rule.IntPoint(j)), copy=True)
                       for j in range(rule.GetNPoints())]
            element, _ = mesh.GetBdrElementAdjacentElement(index)
            center = mfem.Vector(2)
            mesh.GetElementCenter(element, center)
            records.append((edge, samples, center.GetDataArray().copy()))
        return records

    edges = [edge for group in _port_collect(mesh, aperture_edges) for edge in group]
    if not edges:
        raise PortGeometryIncomplete('Select a straight exterior aperture.')
    first = edges[0][0]
    tangent = first[1]-first[0]
    norm = np.linalg.norm(tangent)
    if norm == 0:
        raise ValueError('The aperture has a zero-length segment.')
    tangent /= norm
    # Keep the same transverse field basis on opposite ports.
    axis = 0 if abs(tangent[0]) > 1.e-12 else 1
    tangent *= np.sign(tangent[axis])
    normal = np.array([tangent[1], -tangent[0]])
    normal *= np.sign((first.mean(axis=0)-edges[0][2]) @ normal)

    points = np.vstack([part for edge, samples, _ in edges for part in (edge, samples)])
    relative = points-first[0]
    lo, hi = np.min(relative @ tangent), np.max(relative @ tangent)
    width = hi-lo
    tolerance = max(width*1.e-9, np.max(abs(points))*32*np.finfo(float).eps)
    if width <= tolerance or np.max(abs(relative @ normal)) > tolerance:
        raise ValueError('The aperture must be straight and have nonzero width.')
    intervals = sorted(tuple(sorted((edge-first[0]) @ tangent)) for edge, _, _ in edges)
    if any(abs(left[1]-right[0]) > tolerance for left, right in zip(intervals, intervals[1:])):
        raise ValueError('The aperture must be one connected interval.')
    if any((edge.mean(axis=0)-center) @ normal <= 0 for edge, _, center in edges):
        raise ValueError('The aperture must have one outward direction.')

    ends = [first[0]+s*tangent for s in (lo, hi)]

    def wall_attributes():
        attributes = [set(), set()]
        for index in range(mesh.GetNBE()):
            attr = mesh.GetBdrAttribute(index)
            if attr in selection:
                continue
            vertices = np.array([mesh.GetVertexArray(v) for v in mesh.GetBdrElementVertices(index)])
            for i, end in enumerate(ends):
                if np.min(np.linalg.norm(vertices-end, axis=1)) <= tolerance:
                    if abs((vertices[1]-vertices[0]) @ tangent) > tolerance:
                        raise ValueError('The lateral boundaries must be perpendicular to the aperture.')
                    attributes[i].add(attr)
        return attributes

    groups = _port_collect(mesh, wall_attributes)
    sides = [set().union(*(group[i] for group in groups)) for i in range(2)]
    owners = port_boundary_assignments(port, sides[0] | sides[1])
    if not all(sides) or any(len(nodes) != 1 for nodes in owners.values()):
        raise PortGeometryIncomplete('Assign a boundary condition at both ends of the aperture.')
    phase = 0.
    kind = 'plate'
    nodes = {id(assigned[0]): assigned[0] for assigned in owners.values()}
    if not all(isinstance(node, EM2D_PEC) for node in nodes.values()):
        if len(nodes) != 1 or not isinstance(next(iter(nodes.values())), EM2D_Floquet):
            raise PortGeometryIncomplete('Assign PEC walls or one translated Floquet pair.')
        pair, = nodes.values()
        source = set(convert_sel_txt(pair.src_index_txt, pair._global_ns))
        if sides[0] <= source and not sides[1] & source:
            sign = 1
        elif sides[1] <= source and not sides[0] & source:
            sign = -1
        else:
            raise PortGeometryIncomplete('The aperture endpoints must lie on opposite Floquet sides.')
        _check_planar_pair_mapping(pair, ends, normal, width)
        phase = sign*np.deg2rad(pair.eval_phys_expr(pair.dphase_txt, 'Floquet phase',
                                                   chk_float=True)[0])
        kind = 'periodic_line'
    center = (ends[0]+ends[1])/2
    geometry = PortGeometry(kind=kind, ctr=(*center, 0.), ax1=(0., 0., 1.),
                            ax2=(*tangent, 0.), norm=(*normal, 0.), b=width)
    return geometry, phase


def _check_planar_pair_mapping(pair, ends, normal, width):
    """
    Check the translated image at the aperture and nearby on both sides.
    """
    namespace = dict(pair._global_ns)
    namespace.update(pair._local_ns)
    namespace['np'] = np
    code = compile(pair.map_to_u, '<planar port Floquet mapping>', 'eval')
    tolerance = pair.eval_phys_expr(pair.tol_txt, 'Floquet tolerance', chk_float=True)[0]

    def samples(end):
        return np.array([eval(code, namespace, {'x': x, 'y': y})
                         for x, y in (end, end-width*1.e-3*normal)], dtype=float)

    source, destination = [samples(end) for end in ends]
    if not np.all(np.isfinite(source)) or not np.allclose(source, destination, atol=tolerance, rtol=0.):
        raise ValueError('The Floquet mapping must match translated points along the aperture normal.')
