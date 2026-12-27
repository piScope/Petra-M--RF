"""
Essential traces and mixed interpolation on the EM2Da symmetry axis.
"""

import numpy as np

from petram.mfem_config import use_parallel
from petram.phys.em2da.axis_elimination import (
    assemble_axis_elimination,
    axis_recovery_blocks,
)
from petram.phys.em2da.em2da_base import EM2Da_Bdry
from petram.phys.vtable import VtableElement, Vtable

if use_parallel:
    import mfem.par as mfem
else:
    import mfem.ser as mfem


data = (('t_mode', VtableElement('t_mode', type='int',
                                guilabel='m', default=0.0,
                                tip="mode number")),)


def bdry_constraints():
    return [EM2Da_Axis]


class EM2Da_Axis(EM2Da_Bdry):
    has_essential = True
    secondary_interp = True
    vt = Vtable(data)

    def _mode(self):
        mode, = self.vt.make_value_or_expression(self)
        return mode

    def preprocess_params(self, engine):
        super().preprocess_params(engine)
        mode = self._mode()
        phys = self.get_root_phys()
        mesh = engine.get_mesh(mm=self)
        domains = {
            mesh.GetAttribute(mesh.GetBdrElementAdjacentElement(i)[0])
            for i in range(mesh.GetNBE())
            if mesh.GetBdrAttribute(i) in self._sel_index
        }
        if hasattr(mesh, 'GetComm'):
            domains = set().union(*mesh.GetComm().allgather(domains))
        for attr in sorted(domains):
            domain = engine.find_domain_by_index(phys, attr, check_enabled=True)
            domain_mode, = domain.vt.make_value_or_expression(domain, keys=['t_mode'])
            if mode != domain_mode:
                raise ValueError(f"{self.name()} uses m={mode}, but adjacent "
                                 f"domain {attr} uses m={domain_mode}")

    def get_essential_idx(self, kfes):
        # H1 carries q = r E_phi, and the ND tangential trace is E_z.
        if kfes == 1 or (kfes == 0 and self._mode() != 0):
            return self._sel_index
        return []

    def apply_essential(self, engine, gf, real=False, kfes=0):
        attributes = self.get_essential_idx(kfes)
        if not attributes:
            return
        mesh = gf.FESpace().GetMesh()
        marker = mfem.intArray([int(i in attributes)
                                for i in range(1, mesh.bdr_attributes.Max() + 1)])
        if kfes == 0:
            zero = mfem.Vector(2)
            zero.Assign(0.)
            coeff = mfem.VectorConstantCoefficient(zero)
            gf.ProjectBdrCoefficientTangent(coeff, marker)
        else:
            gf.ProjectBdrCoefficient(mfem.ConstantCoefficient(0.), marker)

    def has_interpolation_contribution2(self, kfes1, kfes2):
        return ((kfes1, kfes2) in ((0, 0), (1, 0))
                and len(self._sel_index) > 0 and abs(self._mode()) == 1)

    def add_interpolation_contribution2(self, engine, kfes1, kfes2,
                                        ess_tdof1, ess_tdof2, *, previous_interp):
        cache = getattr(self, '_axis_interp_blocks', None)
        if cache is None or cache[0] is not previous_interp:
            phys = self.get_root_phys()
            nd_space = engine.get_fes(phys, kfes=0)
            h1_space = engine.get_fes(phys, kfes=1)
            prior_map, omitted = previous_interp
            nd_name, h1_name = phys.dep_vars[:2]
            nd_essential = self._essential_values(engine, phys, nd_space, 0, ess_tdof2)
            # The first call can request either (0, 0) or (1, 0).
            h1_ids = ess_tdof1 if kfes1 == 1 else sum(engine.gl_ess_tdofs[h1_name], [])
            h1_essential = self._essential_values(engine, phys, h1_space, 1, h1_ids)
            for dof in omitted.get(nd_name, ()):
                nd_essential[int(dof)] = 0.
            for dof in omitted.get(h1_name, ()):
                h1_essential[int(dof)] = 0.
            result = assemble_axis_elimination(
                nd_space, h1_space, self._sel_index, self._mode(),
                nd_essential, h1_essential, previous_map=prior_map,
            )
            pee, pqe = axis_recovery_blocks(nd_space, h1_space, result)
            blocks = {(0, 0): (pee, result.eliminated_nd), (1, 0): (pqe, ())}
            self._axis_interp_blocks = (previous_interp, blocks)
        else:
            blocks = cache[1]

        block = blocks.pop((kfes1, kfes2))
        if not blocks:
            del self._axis_interp_blocks
        return block

    def _essential_values(self, engine, phys, space, kfes, ids):
        """
        Project prescribed values using the current physics parameters.
        """
        fixed = dict.fromkeys(ids, 0.)
        if not fixed:
            return fixed
        from petram.phys.em2da.em2da_pec import EM2Da_PEC

        nodes = [node for node in phys.walk_enabled()
                 if node.has_essential and node.get_essential_idx(kfes)]
        if all(type(node) in (EM2Da_Axis, EM2Da_PEC) for node in nodes):
            return fixed

        # Evaluate independently of solver grid functions, whose essential
        # values are updated after interpolation in some assembly paths.
        grid_type = mfem.ParGridFunction if use_parallel else mfem.GridFunction
        values = []
        for real in (True, False):
            grid = grid_type(space)
            grid.Assign(0.)
            for node in nodes:
                node.apply_essential(engine, grid, real=real, kfes=kfes)
            true_values = mfem.Vector()
            grid.GetTrueDofs(true_values)
            values.append(true_values.GetDataArray().copy())

        start = space.GetMyTDofOffset() if use_parallel else 0
        end = start + space.GetTrueVSize()
        owned = {dof: values[0][dof - start] + 1j * values[1][dof - start]
                 for dof in fixed if start <= dof < end}
        if use_parallel:
            nonzero = {dof: value for dof, value in owned.items() if value != 0}
            for part in space.GetComm().allgather(nonzero):
                fixed.update(part)
        else:
            fixed.update(owned)
        return fixed
