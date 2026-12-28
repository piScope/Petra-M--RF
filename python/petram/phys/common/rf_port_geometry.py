#
#  subroutine for analyzing port goemetry
#
from collections import Counter
from dataclasses import dataclass

from petram.helper.geom import find_circle_center_radius
from petram.helper.geom import connect_pairs
from petram.model import Bdry
from petram.mfem_config import use_parallel

import numpy as np

import petram.debug as debug
dprint1, dprint2, dprint3 = debug.init_dprints('RFPortGeomgetry')

if use_parallel:
    import mfem.par as mfem
    from mfem.common.mpi_debug import nicePrint
    from petram.helper.mpi_recipes import *
else:
    import mfem.ser as mfem
    nicePrint = dprint1


def analyze_geom_norm_ref(mesh, ibe, ref):

    el = mesh.GetBdrElement(ibe[0])
    Tr = mesh.GetBdrElementTransformation(ibe[0])
    rules = mfem.IntegrationRules()
    ir = rules.Get(el.GetGeometryType(), 1)
    Tr.SetIntPoint(ir.IntPoint(0))
    nor = mfem.Vector(3)
    mfem.CalcOrtho(Tr.Jacobian(), nor)

    norm = nor.GetDataArray().copy()
    norm = norm / np.sqrt(np.sum(norm**2))

    if ref.strip() == "":
        ref_ptx = None
    else:
        iptx = mesh.extended_connectivity['vert2vert'][int(ref)]
        ref_ptx = mesh.GetVertexArray(iptx)

    return norm, ref_ptx


def analyze_rect_geom(port_model, mesh, ibe, norm):
    data = {}

    edges = np.array([mesh.GetBdrElementEdges(i)[0]
                      for i in ibe]).flatten()
    d = {}
    for x in edges:
        d[x] = x in d
    edges = [x for x in d.keys() if not d[x]]
    ivert = [mesh.GetEdgeVertices(x) for x in edges]
    ivert = connect_pairs(ivert)
    vv = np.vstack([mesh.GetVertexArray(i) for i in ivert])

    data["ctr"] = (np.max(vv, 0) + np.min(vv, 0)) / 2.0
    dprint1("Center " + list(data["ctr"]).__repr__())

    # rectangular port
    # idx = np.argsort(np.sqrt(np.sum((vv - data["ctr"])**2,1)))
    # corners = vv[idx[-4:],:]
    # since vv is cyclic I need to omit last one element here..
    idx = np.argsort(np.sqrt(np.sum((vv[:-1] - data["ctr"])**2, 1)))
    corners = vv[:-1][idx[-4:], :]
    for i in range(4):
        dprint1("Corner " + list(corners[i]).__repr__())
    tmp = np.sort(np.sqrt(np.sum((corners - corners[0, :])**2, 1)))
    data["b"] = tmp[1]
    data["a"] = tmp[2]
    tmp = np.argsort(np.sqrt(np.sum((corners - corners[0, :])**2, 1)))
    data["c"] = corners[0]  # corner
    data["b_vec"] = corners[tmp[1]] - corners[0]
    data["a_vec"] = np.cross(data["b_vec"], norm)
    #            data["a"]_vec = corners[tmp[2]]-corners[0]
    data["b_vec"] = data["b_vec"] / np.sqrt(np.sum(data["b_vec"]**2))
    data["a_vec"] = data["a_vec"] / np.sqrt(np.sum(data["a_vec"]**2))
    if np.sum(np.cross(data["a_vec"], data["b_vec"]) * norm) > 0:
        data["a_vec"] = -data["a_vec"]

    if port_model.mode == 'TEM':
        '''
        special handling
        set a vector along PEC-like edge, regardless the actual
        length of edges
        '''
        for i in range(nbe):
            if (edges[0] in mesh.GetBdrElementEdges(i)[0] and
                    port_model._sel_index[0] != mesh.GetBdrAttribute(i)):
                dprint1("Checking surface :", mesh.GetBdrAttribute(i))
                attr = mesh.GetBdrAttribute(i)
                break
        for node in port_model.get_root_phys().walk():
            if not isinstance(node, Bdry):
                continue
            if not node.enabled:
                continue
            if attr in node._sel_index:
                break
        from petram.model import Pair
        ivert = mesh.GetEdgeVertices(edges[0])
        vect = mesh.GetVertexArray(
            ivert[0]) - mesh.GetVertexArray(ivert[1])
        vect = vect / np.sqrt(np.sum(vect**2))
        do_swap = False
        if (isinstance(node, Pair) and
                np.abs(np.sum(data["a_vec"] * vect)) > 0.9):
            do_swap = True
        if (not isinstance(node, Pair) and
                np.abs(np.sum(data["a_vec"] * vect)) < 0.001):
            do_swap = True
        if do_swap:
            dprint1("swapping port edges")
            tmp = data["a_vec"]
            data["a_vec"] = -data["b_vec"]
            data["b_vec"] = tmp
            # - sign is to keep a \times b direction.
            tmp = data["a"]
            data["a"] = data["b"]
            data["b"] = tmp
    if data["a_vec"][np.argmax(np.abs(data["a_vec"]))] < 0:
        data["a_vec"] = -data["a_vec"]
        data["b_vec"] = -data["b_vec"]
    dprint1("Long Edge  " + data["a"].__repr__())
    dprint1("Long Edge Vec." + list(data["a_vec"]).__repr__())
    dprint1("Short Edge  " + data["b"].__repr__())
    dprint1("Short Edge Vec." + list(data["b_vec"]).__repr__())

    return data, vv


def analyze_coax_geom(mesh, ibe, norm, ref_ptx):
    data = {}

    edges = np.array([mesh.GetBdrElementEdges(i)[0]
                      for i in ibe]).flatten()
    d = {}
    for x in edges:
        d[x] = x in d
    edges = [x for x in d.keys() if not d[x]]
    ivert = [mesh.GetEdgeVertices(x) for x in edges]
    iv1, iv2 = connect_pairs(ivert)  # index of outer/inner circles
    vv1 = np.vstack([mesh.GetVertexArray(i) for i in iv1])
    vv2 = np.vstack([mesh.GetVertexArray(i) for i in iv2])
    ctr1, a1 = find_circle_center_radius(vv1, norm)
    ctr2, b1 = find_circle_center_radius(vv2, norm)
    data["ctr"] = np.mean((ctr1, ctr2), 0)
    data["a"] = a1 if a1 < b1 else b1
    data["b"] = a1 if a1 > b1 else b1

    ax1 = ref_ptx - data["ctr"]
    ax1 = ax1/np.sqrt(np.sum(ax1**2))
    ax2 = np.cross(norm, data["ctr"])
    data["ax1"] = ax1
    data["ax2"] = ax2

    dprint1("Big R:  " + data["b"].__repr__())
    dprint1("Small R: " + data["a"].__repr__())
    dprint1("Center:  " + data["ctr"].__repr__())
    dprint1("Axis1:  " + data["ax1"].__repr__())
    dprint1("Axis2:  " + data["ax2"].__repr__())
    return data, vv1


def analyze_circular_geom(mesh, ibe, norm, ref_ptx):
    data = {}

    edges = np.array([mesh.GetBdrElementEdges(i)[0]
                      for i in ibe]).flatten()
    d = {}
    for x in edges:
        d[x] = x in d
    edges = [x for x in d.keys() if not d[x]]
    ivert = [mesh.GetEdgeVertices(x) for x in edges]
    iv1 = connect_pairs(ivert)  # index of outer/inner circles
    vv1 = np.vstack([mesh.GetVertexArray(i) for i in iv1])
    ctr, a1 = find_circle_center_radius(vv1, norm)
    data["ctr"] = ctr
    data["a"] = a1

    ax1 = ref_ptx - data["ctr"]
    ax1 = ax1/np.sqrt(np.sum(ax1**2))
    ax2 = np.cross(norm, ax1)
    data["ax1"] = ax1
    data["ax2"] = ax2

    dprint1("Radius:  " + data["a"].__repr__())
    dprint1("Center:  " + data["ctr"].__repr__())
    dprint1("Axis1:  " + data["ax1"].__repr__())
    dprint1("Axis2:  " + data["ax2"].__repr__())

    return data, vv1


# New structured analyzers share these mesh operations. The legacy routines
# above retain their coefficient conventions until the MFEM adapter is migrated.
class PortGeometryIncomplete(ValueError):
    """
    Port configuration is still missing information required for analysis.
    """


@dataclass
class PortAperture:
    """
    Mesh-derived aperture topology and samples, shared by geometry analyzers.
    """

    vertices: dict
    perimeter: list
    samples: np.ndarray
    norm: np.ndarray
    ref: object
    tolerance: float
    vertex_ids: list
    perimeter_samples: dict


def _port_comm(mesh):
    """
    Use the mesh communicator for a ParMesh, including subcommunicators.
    """
    return mesh.GetComm() if hasattr(mesh, 'GetComm') else None


def _port_collect(mesh, operation):
    """
    Collect compact boundary records and propagate local errors to all ranks.
    """
    comm = _port_comm(mesh)
    if comm is None:
        return [operation()]
    try:
        result = operation(), None
    except Exception as error:
        # Every rank must reach the gather even when native-mesh input or a
        # reference lookup fails locally.
        result = None, (isinstance(error, PortGeometryIncomplete), str(error))
    results = comm.allgather(result)
    for value, error in results:
        if error is not None:
            incomplete, message = error
            raise (PortGeometryIncomplete if incomplete else ValueError)(message)
    return [value for value, error in results]


def _port_vertex_ids(mesh):
    """
    Identify shared vertices without merging geometrically coincident points.
    """
    if _port_comm(mesh) is None:
        return list(range(mesh.GetNV()))
    indices = mfem.intArray()
    mesh.GetGlobalVertexIndices(indices)
    return list(indices)


def _port_face_records(mesh, indices, vertex_ids):
    """
    Sample actual MFEM boundary transformations, including curved geometry.
    """
    records = []
    for index in indices:
        face_index = mesh.GetBdrElementFaceIndex(index)
        if mesh.GetFaceElements(face_index)[1] >= 0:
            raise ValueError('Analytical ports require an exterior aperture with a unique outward side.')
        vertices = list(mesh.GetBdrElementVertices(index))
        transformation = mesh.GetBdrElementTransformation(index)
        geometry = mesh.GetBdrElementBaseGeometry(index)
        rule = mfem.IntRules.Get(geometry, max(2, 2*transformation.Order()+2))
        element, info = mesh.GetBdrElementAdjacentElement(index)
        center = mfem.Vector(3)
        mesh.GetElementCenter(element, center)
        points, normals = [], []
        for j in range(rule.GetNPoints()):
            ip = rule.IntPoint(j)
            transformation.SetIntPoint(ip)
            point = np.array(transformation.Transform(ip), copy=True)
            normal = mfem.Vector(3)
            mfem.CalcOrtho(transformation.Jacobian(), normal)
            normal = normal.GetDataArray().copy()
            normal /= np.linalg.norm(normal)
            if np.dot(normal, point-center.GetDataArray()) < 0:
                normal = -normal
            points.append(point)
            normals.append(normal)
        edge_samples = {}
        for edge in mesh.GetBdrElementEdges(index)[0]:
            edge_vertices = mesh.GetEdgeVertices(edge)
            key = tuple(sorted(vertex_ids[v] for v in edge_vertices))
            transform = mesh.GetEdgeTransformation(edge)
            rule = mfem.IntRules.Get(mfem.Geometry.SEGMENT, max(2, 2*transform.Order()+2))
            edge_samples[key] = np.array([transform.Transform(rule.IntPoint(j))
                                          for j in range(rule.GetNPoints())])
        records.append({'vertices': tuple(vertex_ids[v] for v in vertices),
                        'coordinates': np.array([mesh.GetVertexArray(v) for v in vertices]),
                        'samples': np.array(points), 'normals': np.array(normals),
                        'attribute': mesh.GetBdrAttribute(index), 'edge_samples': edge_samples})
    return records


def _meridional_edge_records(mesh, selection, normal_axis):
    """
    Sample selected meridional edges and identify their exterior side.
    """
    records = []
    for index in range(mesh.GetNBE()):
        if mesh.GetBdrAttribute(index) not in selection:
            continue
        face = mesh.GetBdrElementFaceIndex(index)
        if mesh.GetFaceElements(face)[1] >= 0:
            raise ValueError('Meridional ports require an exterior aperture.')
        vertices = [mesh.GetVertexArray(v) for v in mesh.GetBdrElementVertices(index)]
        endpoints = np.array(vertices)
        transform = mesh.GetBdrElementTransformation(index)
        rule = mfem.IntRules.Get(mfem.Geometry.SEGMENT, max(2, 2*transform.Order()+2))
        samples = [np.array(transform.Transform(rule.IntPoint(j)), copy=True)
                   for j in range(rule.GetNPoints())]
        element, _ = mesh.GetBdrElementAdjacentElement(index)
        center = mfem.Vector(2)
        mesh.GetElementCenter(element, center)
        outward = np.sign(endpoints[:, normal_axis].mean()-center[normal_axis])
        records.append((endpoints, np.array(samples), outward))
    return records


def _port_edges(vertices):
    """
    Return topology-based unoriented edges of a boundary polygon.
    """
    return [tuple(sorted((a, b))) for a, b in
            zip(vertices, vertices[1:]+vertices[:1])]


def port_boundary_selection(node, attributes):
    """
    Resolve current GUI/script selection text without changing model state.
    """
    from petram.model import Pair, convert_sel_txt

    selected = list(convert_sel_txt(node.sel_index_txt, node._global_ns))
    if selected == ['remaining']:
        return None
    if selected == ['all']:
        return set(attributes)
    if isinstance(node, Pair):
        selected += list(convert_sel_txt(node.src_index_txt, node._global_ns))
    return set(int(value) for value in selected) & set(attributes)


def extract_port_aperture(port, mesh, resolve_reference=False, *, selection=None):
    """
    Extract one planar aperture collectively, using all selected attributes.
    """
    if mesh.Dimension() != 3 or mesh.SpaceDimension() != 3:
        raise ValueError('Analytical EM3D ports require a three-dimensional volume mesh.')
    attributes = set().union(*_port_collect(
        mesh, lambda: set(mesh.bdr_attributes.ToList())))
    selected = (port_boundary_selection(port, attributes) if selection is None
                else set(selection) & attributes)
    if not selected:
        raise PortGeometryIncomplete('Select the port aperture before analyzing its geometry.')
    vertex_ids = _port_vertex_ids(mesh)
    groups = _port_collect(mesh, lambda: _port_face_records(
        mesh, [i for i in range(mesh.GetNBE()) if mesh.GetBdrAttribute(i) in selected],
        vertex_ids))
    faces = [face for group in groups for face in group]
    if not faces:
        raise PortGeometryIncomplete('The selected aperture is unavailable on the current mesh.')
    # A boundary face may be present more than once in an attributed partition.
    faces = list({tuple(sorted(face['vertices'])): face for face in faces}.values())
    vertices = {v: p for face in faces for v, p in
                zip(face['vertices'], face['coordinates'])}
    coordinates = np.array(list(vertices.values()))
    scale = np.linalg.norm(np.ptp(coordinates, axis=0))
    tolerance = scale*1e-8 + 64*abs(np.spacing(np.max(np.abs(coordinates))))
    samples = np.vstack([face['samples'] for face in faces]+[coordinates])
    normals = np.vstack([face['normals'] for face in faces])
    norm = normals[0]
    if (not np.allclose(normals, norm, atol=1e-8, rtol=0) or
            np.max(np.abs((samples-samples[0]) @ norm)) > tolerance):
        raise ValueError('An analytical port aperture must be planar with one outward normal.')
    edges = Counter(edge for face in faces for edge in _port_edges(face['vertices']))
    if any(count > 2 for count in edges.values()):
        raise ValueError('The port aperture perimeter is nonmanifold.')
    perimeter = [edge for edge, count in edges.items() if count == 1]
    if not perimeter:
        raise ValueError('The port aperture has no perimeter.')

    def reference():
        if not resolve_reference or not port.ref_pt.strip():
            return None
        if not hasattr(mesh, 'extended_connectivity'):
            raise PortGeometryIncomplete('Build mesh point connectivity before resolving a port reference point.')
        table = mesh.extended_connectivity['vert2vert']
        key = int(port.ref_pt)
        return np.array(mesh.GetVertexArray(table[key]), copy=True) if key in table else None

    refs = [ref for ref in _port_collect(mesh, reference) if ref is not None]
    if resolve_reference and port.ref_pt.strip() and not refs:
        raise PortGeometryIncomplete('The port reference point is unavailable on the current mesh.')
    if refs and any(np.linalg.norm(ref-refs[0]) > tolerance for ref in refs):
        raise ValueError('Port reference points disagree across mesh partitions.')
    perimeter_samples = {edge: points for face in faces for edge, points in face['edge_samples'].items()
                         if edge in perimeter}
    return PortAperture(vertices, perimeter, samples, norm.copy(),
                        refs[0] if refs else None, tolerance, vertex_ids, perimeter_samples)


def port_perimeter_loops(aperture):
    """
    Order closed perimeter loops and reject disconnected or branching rims.
    """
    neighbors = {}
    for a, b in aperture.perimeter:
        neighbors.setdefault(a, []).append(b)
        neighbors.setdefault(b, []).append(a)
    if any(len(adjacent) != 2 for adjacent in neighbors.values()):
        raise ValueError('The port perimeter must consist of closed, unbranched loops.')
    unseen, loops = set(neighbors), []
    while unseen:
        first = min(unseen)
        previous, current, loop = None, first, []
        while current not in loop:
            loop.append(current)
            unseen.remove(current)
            adjacent = neighbors[current]
            following = adjacent[0] if adjacent[0] != previous else adjacent[1]
            previous, current = current, following
        if current != first:
            raise ValueError('The port perimeter does not form a closed loop.')
        loops.append(loop)
    return loops


def port_rectangle(aperture):
    """
    Fit four straight orthogonal sides, independent of perimeter subdivision.
    """
    loops = port_perimeter_loops(aperture)
    if len(loops) != 1:
        raise ValueError('A rectangular aperture must have one perimeter loop.')
    points = np.array([aperture.vertices[v] for v in loops[0]])
    sides = np.roll(points, -1, axis=0)-points
    lengths = np.linalg.norm(sides, axis=1)
    directions = sides/lengths[:, None]
    turns = np.linalg.norm(np.cross(np.roll(directions, 1, axis=0), directions), axis=1)
    corners = points[turns > 1e-7]
    if len(corners) != 4:
        raise ValueError('The port aperture must have four straight rectangular sides.')
    edges = np.roll(corners, -1, axis=0)-corners
    lengths = np.linalg.norm(edges, axis=1)
    directions = edges/lengths[:, None]
    if (not np.allclose(lengths[:2], lengths[2:], atol=aperture.tolerance, rtol=0) or
            not np.allclose(np.sum(directions*np.roll(directions, 1, axis=0), axis=1),
                            0, atol=1e-8, rtol=0)):
        raise ValueError('The port perimeter is not a rectangle.')
    center = np.mean(corners, axis=0)
    # Deterministic tie-break for square apertures, independent of mesh numbering.
    axes = []
    for axis, length in zip(directions[:2], lengths[:2]):
        if axis[np.argmax(np.abs(axis))] < 0:
            axis = -axis
        axes.append((length, axis))
    if abs(lengths[0]-lengths[1]) <= aperture.tolerance:
        axes.sort(key=lambda item: tuple(item[1]), reverse=True)
    else:
        axes.sort(key=lambda item: item[0], reverse=True)
    a, ax1 = axes[0]
    b = axes[1][0]
    ax2 = np.cross(aperture.norm, ax1)
    # Curved side edges cannot be inferred from their corner vertices alone.
    uv = (aperture.samples-center) @ np.array([ax1, ax2]).T
    if np.any(np.abs(uv) > np.array([a, b])/2+aperture.tolerance):
        raise ValueError('The aperture geometry extends outside its rectangular perimeter.')
    rim = np.vstack(list(aperture.perimeter_samples.values()))
    uv = (rim-center) @ np.array([ax1, ax2]).T
    distances = np.abs(np.abs(uv)-np.array([a, b])/2)
    if np.any(np.min(distances, axis=1) > aperture.tolerance):
        raise ValueError('A rectangular aperture must have straight perimeter edges.')
    return center, ax1, ax2, a, b


def port_circle(aperture, loop):
    """
    Fit every rim vertex to a circle in the aperture plane.
    """
    points = np.array([aperture.vertices[v] for v in loop])
    origin = points.mean(axis=0)
    axis = points[0]-origin
    axis /= np.linalg.norm(axis)
    second = np.cross(aperture.norm, axis)
    xy = (points-origin) @ np.array([axis, second]).T
    matrix = np.column_stack((2*xy, np.ones(len(xy))))
    solution, residual, rank, singular = np.linalg.lstsq(matrix, np.sum(xy*xy, axis=1), rcond=None)
    if rank < 3:
        raise ValueError('A circular perimeter needs at least three distinct noncollinear vertices.')
    center = origin+solution[0]*axis+solution[1]*second
    radii = np.linalg.norm(points-center, axis=1)
    radius = radii.mean()
    if np.max(np.abs(radii-radius)) > aperture.tolerance:
        raise ValueError('The aperture perimeter is not circular.')
    return center, radius


def port_angular_axes(aperture, center):
    """
    Project the reference ray into the aperture and enforce outward handedness.
    """
    if aperture.ref is None:
        raise PortGeometryIncomplete('Select a reference point to define the port angular origin.')
    axis = aperture.ref-center
    axis -= np.dot(axis, aperture.norm)*aperture.norm
    length = np.linalg.norm(axis)
    if length <= aperture.tolerance:
        raise ValueError('The port reference ray has zero projection onto the aperture.')
    axis /= length
    return axis, np.cross(aperture.norm, axis)


def port_neighbor_faces(port, mesh, aperture):
    """
    Collect complete neighboring boundary attributes touching the perimeter.
    """
    perimeter = set(aperture.perimeter)
    def neighboring_attributes():
        attributes = set()
        for i in range(mesh.GetNBE()):
            ids = tuple(aperture.vertex_ids[v] for v in mesh.GetBdrElementVertices(i))
            if perimeter.intersection(_port_edges(ids)):
                attributes.add(mesh.GetBdrAttribute(i))
        return attributes
    attributes = set().union(*_port_collect(mesh, neighboring_attributes))
    selected = port_boundary_selection(port, attributes)
    attributes -= selected
    groups = _port_collect(mesh, lambda: _port_face_records(
        mesh, [i for i in range(mesh.GetNBE()) if mesh.GetBdrAttribute(i) in attributes],
        aperture.vertex_ids))
    faces = [face for group in groups for face in group]
    return list({tuple(sorted(face['vertices'])): face for face in faces}.values())


def port_boundary_assignments(port, attributes):
    """
    Resolve enabled assignments including the effective remaining default.
    """
    assignments = {attr: [] for attr in attributes}
    remaining = None
    for node in port.get_root_phys().walk_enabled():
        if not isinstance(node, Bdry):
            continue
        selection = port_boundary_selection(node, attributes)
        if selection is None:
            remaining = node
            continue
        if node.is_secondary_condition:
            continue
        for attr in selection:
            assignments[attr].append(node)
    if remaining is not None:
        for nodes in assignments.values():
            if not nodes:
                nodes.append(remaining)
    return assignments


def _extract_meridional_port_interval(mesh, selection, normal_axis, direction, coordinate):
    """
    Return the tangent interval and outward normal of a straight exterior edge.
    """
    selection = set(selection)
    records = [record for part in _port_collect(
        mesh, lambda: _meridional_edge_records(mesh, selection, normal_axis))
               for record in part]
    if not records:
        raise ValueError(f'Select the {direction} aperture.')
    tangent_axis = 1-normal_axis
    points = np.vstack([part for edge, samples, _ in records for part in (edge, samples)])
    a, b = points[:, tangent_axis].min(), points[:, tangent_axis].max()
    position = points[:, normal_axis].mean()
    tol = max((b-a)*1e-9, np.max(np.abs(points))*32*np.finfo(float).eps)
    if np.ptp(points[:, normal_axis]) > tol:
        raise ValueError(f'The {direction} aperture must lie at a constant {coordinate}.')
    if b <= a:
        raise ValueError(f'The {direction} aperture requires a nonzero interval.')
    intervals = sorted(tuple(sorted(edge[:, tangent_axis])) for edge, _, _ in records)
    if any(abs(left[1]-right[0]) > tol for left, right in zip(intervals, intervals[1:])):
        raise ValueError(f'The {direction} aperture must be one connected interval.')
    normals = {sign for _, _, sign in records}
    if normals not in ({-1.}, {1.}):
        raise ValueError(f'The {direction} aperture must have one outward direction.')
    return a, b, position, normals.pop(), tol


def extract_axial_port_interval(mesh, selection):
    """
    Return radial endpoints, z, outward axial sign, and geometric tolerance.
    """
    return _extract_meridional_port_interval(mesh, selection, 1, 'axial', 'z')


def extract_radial_port_interval(mesh, selection):
    """
    Return axial endpoints, r, outward radial sign, and geometric tolerance.
    """
    return _extract_meridional_port_interval(mesh, selection, 0, 'radial', 'r')
