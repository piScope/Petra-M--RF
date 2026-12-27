"""

Normal-trace interpolation for the EM2Da symmetry axis.

"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.sparse import csr_matrix, hstack, vstack

from petram.mfem_config import use_parallel

if use_parallel:
    import mfem.par as mfem
    from mfem.common.chypre import CHypreMat
    from mfem.common.parcsr_extra import ToScipyCoo
else:
    import mfem.ser as mfem


@dataclass
class AxisElimination:
    """
    Recovery coefficients on the ranks owning the eliminated ND DOFs.

    Each row recovers owned_nd[i] as from_nd @ e + from_h1 @ q + offset.
    The columns and both DOF ID lists use global true-DOF numbering.
    """

    eliminated_nd: np.ndarray
    owned_nd: np.ndarray
    from_nd: csr_matrix
    from_h1: csr_matrix
    offset: np.ndarray


def axis_moments(nd_space, h1_space, axis_attributes):
    """
    Assemble the local rows of N and N G in global true-DOF coordinates.

    Use discontinuous test functions of the ND order on the selected axis
    edges. The same oriented normal and line measure are used in both
    operators, so the normal orientation cancels in the axis equation.
    """
    from petram.helper.hcurl_normal import hcurln

    mesh = nd_space.GetParMesh() if use_parallel else nd_space.GetMesh()
    
    axis_attributes = list(axis_attributes)
    attrs = mfem.intArray(axis_attributes)
    submesh_type = mfem.ParSubMesh if use_parallel else mfem.SubMesh
    trace_mesh = submesh_type.CreateFromBoundary(mesh, attrs)
    trace_fec = mfem.L2_FECollection(nd_space.GetMaxElementOrder(), 1)
    space_type = mfem.ParFiniteElementSpace if use_parallel else mfem.FiniteElementSpace
    trace_space = space_type(trace_mesh, trace_fec)
    
    normal = hcurln(nd_space, trace_space, (mfem.ConstantCoefficient(1.), None),
                    bdr=axis_attributes)

    operator_type = (mfem.ParDiscreteLinearOperator if use_parallel
                     else mfem.DiscreteLinearOperator)
    gradient = operator_type(h1_space, nd_space)
    interpolator = mfem.GradientInterpolator()
    gradient.AddDomainInterpolator(interpolator)
    gradient.Assemble()
    gradient.Finalize()
    
    if use_parallel:
        grad_mat = gradient.ParallelAssemble()
        normal_grad = normal.dot(CHypreMat(grad_mat, None))
        return normal.get_local_coo().tocsr(), normal_grad.get_local_coo().tocsr()

    grad_mat = gradient.SpMat()
    grad_csr = csr_matrix((grad_mat.GetDataArray(), grad_mat.GetJArray(),
                           grad_mat.GetIArray()), shape=(grad_mat.Height(), grad_mat.Width()))
    normal = normal.tocsr()
    return normal, normal @ grad_csr


def _expand_columns(values, columns, width):
    compact = csr_matrix(values)
    return csr_matrix((compact.data, columns[compact.indices], compact.indptr),
                      shape=(compact.shape[0], width))


def _pivot_qr(matrix, tolerance):
    basis, upper, order = qr(matrix, mode='economic', pivoting=True)
    diag = np.abs(upper.diagonal())
    rank = np.count_nonzero(diag > tolerance * diag.max(initial=0.))
    return basis[:, :rank], upper[:rank, :rank], order[:rank]


def _eliminate_columns(matrix, eligible, tolerance):
    columns = np.unique(matrix.indices)
    values = matrix[:, columns].toarray()
    candidates = np.flatnonzero(np.isin(columns, eligible))
    basis, upper, pivots = _pivot_qr(values[:, candidates], tolerance)
    dependent = candidates[pivots]
    independent = np.ones(len(columns), dtype=bool)
    independent[dependent] = False
    remaining = columns[independent]
    unchanged = values[:, independent]
    x = -solve_triangular(upper, basis.conj().T @ unchanged)
    residual = unchanged + values[:, dependent] @ x
    scale = np.max(np.abs(unchanged), axis=0, initial=0.)
    residual[np.abs(residual) <= tolerance * scale] = 0
    rows = _expand_columns(x, remaining, matrix.shape[1])
    return columns[dependent], rows, remaining, residual, scale


def _interface_rows(columns, residual, scale, interface, width, tolerance):
    shared = np.isin(columns, interface)
    basis, _, _ = _pivot_qr(residual[:, shared], tolerance)
    reduced = basis.conj().T @ residual
    remainder = residual - basis @ reduced
    compatible = np.all(np.abs(remainder) <= tolerance * scale)
    return _expand_columns(reduced, columns, width), compatible


def _constraint_matrix(normal, normal_grad, m, nd_essential, h1_essential):
    nd_size = normal.shape[1]
    h1_size = normal_grad.shape[1]
    coeffs = hstack((normal, -normal_grad / (1j * m)), format='csr')
    indices = np.array([*nd_essential, *(nd_size + j for j in h1_essential)],
                       dtype=int)
    values = np.array([*nd_essential.values(), *h1_essential.values()], dtype=complex)
    constant = coeffs[:, indices] @ values
    entries = coeffs.tocoo()
    keep = ~np.isin(entries.col, indices)
    free = csr_matrix((entries.data[keep], (entries.row[keep], entries.col[keep])),
                      shape=(normal.shape[0], nd_size + h1_size))
    return hstack((free, csr_matrix(constant[:, None])), format='csr')


def _solve_interface(comm, request, interface, tolerance):
    gathered = comm.gather(request, root=0)
    replies = None
    if comm.rank == 0:
        matrix = vstack([item[0] for item in gathered], format='csr')
        ids, rows, _, residual, _ = _eliminate_columns(matrix, interface, tolerance)
        if np.any(residual):
            replies = [None] * comm.size
        else:
            replies = []
            for _, used_columns, start, end in gathered:
                owned = (start <= ids) & (ids < end)
                needed = owned | np.isin(ids, used_columns)
                replies.append((ids, ids[needed], rows[needed]))
    reply = comm.scatter(replies, root=0)
    if reply is None:
        raise ValueError("Axis constraints are incompatible after shared ND elimination")
    return reply


def eliminate_axis_moments(normal, normal_grad, m, nd_essential, h1_essential,
                           owned_nd, shared_nd=(), comm=None, *, tolerance=1e-10):
    """
    Eliminate the ND unknowns in N e = N G q / (i m).

    Essential inputs are dictionaries mapping global true-DOF IDs to
    prescribed values. The ownership range is [start, end). In MPI, pass
    the shared ND IDs used by the local moment rows. The numerical work
    uses only active columns. The root QR receives only the compressed
    interface equations. Nonzero prescribed values produce a recovery
    offset for the caller to lift when applying the interpolation.
    """
    if abs(m) != 1:
        raise ValueError("Axis elimination requires m=+1 or m=-1")
    start, end = owned_nd
    nd_size = normal.shape[1]
    h1_size = normal_grad.shape[1]
    matrix = _constraint_matrix(normal, normal_grad, m, nd_essential, h1_essential)
    active_nd = np.unique(matrix.indices[matrix.indices < nd_size])
    if comm is None:
        interface = np.empty(0, dtype=int)
    else:
        remote = active_nd[(active_nd < start) | (active_nd >= end)]
        on_interface = np.union1d(np.intersect1d(active_nd, shared_nd), remote)
        interface = np.unique(np.concatenate(comm.allgather(on_interface)))
    eligible = np.setdiff1d(active_nd, interface)
    ids, rows, rest, residual, scale = _eliminate_columns(matrix, eligible, tolerance)

    if comm is None:
        if np.any(residual):
            raise ValueError("Axis constraints are incompatible after ND elimination")
        all_ids = ids
    else:
        reduced, compatible = _interface_rows(rest, residual, scale, interface,
                                               matrix.shape[1], tolerance)
        if not all(comm.allgather(compatible)):
            raise ValueError("Axis constraints leave a residual outside the shared ND DOFs")

        used_shared = np.intersect1d(rows.indices, interface)
        request = (reduced, used_shared, start, end)
        root_ids, shared_ids, shared_rows = _solve_interface(comm, request, interface,
                                                             tolerance)
        rows = rows + rows[:, shared_ids] @ shared_rows
        # The dependent shared coordinates are now represented by shared_rows.
        rows = rows.tocoo()
        keep = ~np.isin(rows.col, root_ids)
        rows = csr_matrix((rows.data[keep], (rows.row[keep], rows.col[keep])),
                          shape=rows.shape)

        owned = (start <= shared_ids) & (shared_ids < end)
        ids = np.concatenate((ids, shared_ids[owned]))
        rows = vstack((rows, shared_rows[owned]), format='csr')
        all_ids = np.concatenate(comm.allgather(ids))

    order = np.argsort(ids)
    rows = rows[order]
    return AxisElimination(np.sort(all_ids), ids[order], rows[:, :nd_size],
                           rows[:, nd_size:nd_size + h1_size],
                           rows[:, -1].toarray().ravel())


def _local_hypre(matrix, col_space):
    start = col_space.GetMyTDofOffset()
    end = start + col_space.GetTrueVSize()
    cols = [start, end, matrix.shape[1]]
    real = csr_matrix(matrix.real, dtype=float)
    imag = csr_matrix(matrix.imag, dtype=float) if np.iscomplexobj(matrix) else None
    return CHypreMat(real, imag, col_starts=cols)


def _constraint_product(moments, block, space):
    from petram.helper.block_matrix import One

    if block is None:
        return None
    if isinstance(block, One):
        return moments
    if use_parallel:
        product = _local_hypre(moments, space).dot(block.transpose())
        return product.get_local_coo().tocsr()
    return (moments @ block.transpose().tocsr()).tocsr()


def _retained_axis_moments(normal, normal_grad, nd_space, h1_space, m, previous_map):
    # The stored P has reconstruction x = P.T @ y. Apply that
    # reconstruction to the two column blocks of the constraint.
    nd_part = _constraint_product(normal, previous_map[0, 0], nd_space)
    h1_part = _constraint_product(normal_grad, previous_map[1, 1], h1_space)
    nd_cross = _constraint_product(normal_grad, previous_map[0, 1], h1_space)
    h1_cross = _constraint_product(normal, previous_map[1, 0], nd_space)
    if nd_cross is not None:
        nd_part = nd_part - nd_cross / (1j * m)
    if h1_cross is not None:
        h1_part = h1_part - (1j * m) * h1_cross
    return nd_part, h1_part


def assemble_axis_elimination(nd_space, h1_space, axis_attributes, m,
                              nd_essential, h1_essential, *, previous_map=None):
    """
    Build the axis recovery map using the engine's ND and H1 spaces.

    When an earlier interpolation map is supplied, express the normal
    trace equations in its retained coordinates before choosing pivots.
    """
    normal, normal_grad = axis_moments(nd_space, h1_space, axis_attributes)
    if previous_map is not None:
        normal, normal_grad = _retained_axis_moments(
            normal, normal_grad, nd_space, h1_space, m, previous_map)
    comm = nd_space.GetComm() if use_parallel else None
    start = nd_space.GetMyTDofOffset() if use_parallel else 0
    end = start + nd_space.GetTrueVSize()
    shared = np.empty(0, dtype=int)
    if use_parallel:
        group_comm = nd_space.GroupComm()
        groups = group_comm.GroupLDofTable()
        ldofs = mfem.intArray()
        dofs = []
        for group in range(1, groups.Size()):
            groups.GetRow(group, ldofs)
            dofs.extend(ldofs.ToList())
        prolongation = ToScipyCoo(nd_space.Dof_TrueDof_Matrix()).tocsr()
        shared = np.unique(prolongation[dofs].indices)
    return eliminate_axis_moments(normal, normal_grad, m, nd_essential, h1_essential,
                                  (start, end), shared, comm)


def axis_recovery_blocks(nd_space, h1_space, elimination):
    """
    Return the (ND, ND) and (H1, ND) blocks of the engine's stored P.
    """
    from petram.helper.block_matrix import convert_to_ScipyCoo

    needs_lift = bool(np.any(elimination.offset))
    if use_parallel:
        needs_lift = nd_space.GetComm().allreduce(needs_lift)
    if needs_lift:
        raise ValueError("Axis symmetry with m +/-1 requires Ez=0 and rEphi=0. "
                         "after applying essential values")

    start = nd_space.GetMyTDofOffset() if use_parallel else 0
    size = nd_space.GetTrueVSize()
    dependent = elimination.owned_nd - start
    retained = np.setdiff1d(np.arange(size), dependent)

    local = elimination.from_nd.tocoo()
    rows = np.concatenate((dependent[local.row], retained))
    cols = np.concatenate((local.col, start + retained))
    data = np.concatenate((local.data, np.ones(len(retained))))
    t_ee = csr_matrix((data, (rows, cols)), shape=(size, local.shape[1]))

    local = elimination.from_h1.tocoo()
    t_eq = csr_matrix((local.data, (dependent[local.row], local.col)),
                      shape=(size, local.shape[1]))
    if use_parallel:
        return (_local_hypre(t_ee, nd_space).transpose(),
                _local_hypre(t_eq, h1_space).transpose())
    return (convert_to_ScipyCoo(t_ee.transpose()),
            convert_to_ScipyCoo(t_eq.transpose()))
