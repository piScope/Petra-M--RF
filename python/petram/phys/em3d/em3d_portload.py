from __future__ import print_function
from petram.phys.vtable import VtableElement, Vtable
from petram.phys.em3d.em3d_base import EM3D_Bdry, EM3D_Domain
from petram.phys.phys_model import Phys
from petram.model import Bdry
from petram.mfem_config import use_parallel
'''

   Port load. Define an external circuite attached to Port BC using
   external S-matrix

'''

import numpy as np
from numpy import pi

import petram.debug as debug
dprint1, dprint2, dprint3 = debug.init_dprints('EM3D_PortLoad')


if use_parallel:
    import mfem.par as mfem
    from mfem.common.mpi_debug import nicePrint
    '''
   from mpi4py import MPI
   num_proc = MPI.COMM_WORLD.size
   myid     = MPI.COMM_WORLD.rank
   '''
else:
    import mfem.ser as mfem
    nicePrint = dprint1

data = (('port_s', VtableElement('port_s', type='array',
                                 guilabel='external S-mat',
                                 default="Smat",
                                 tip="External circuit S-matrix. Order the coupled modes "
                                     "by port ID list, then retained-mode order within each port. "
                                     "External drive channels come last.")),
        ('port_id', VtableElement('port_id', type='array',
                                  guilabel='coupled ports',
                                  default="1, 2",
                                  tip="EM3D ports ID coupled with in S-matrix order.")),
        ('ext_drive', VtableElement('ext_drive', type='array',
                                    guilabel='external drive',
                                    default="",
                                    tip="Complex incoming amplitudes at the external "
                                        "circuit's drive channels in Petra-M's exp(-j omega t) "
                                        "convention. Leave blank for a passive load.")),
        ('propagating_only', VtableElement(
            'propagating_only', type='bool', guilabel='Couple only propagating modes',
            default=False,
            tip="Supply S-matrix rows and columns only for propagating modes and "
                "external drive channels. Retained evanescent modes as treated as matched port.")),)


def bdry_constraints():
    return [EM3D_PortLoad]


class EM3D_PortLoad(EM3D_Bdry):
    extra_diagnostic_print = True
    vt = Vtable(data)

    def __init__(self):
        super(EM3D_PortLoad, self).__init__()

    def extra_DoF_name(self):
        return self.get_root_phys().dep_vars[0] + "_"+self.name().lower()

    def get_probes(self):
        return [self.get_root_phys().dep_vars[0] + "_"+self.name().lower()]

    def attribute_set(self, v):
        super(EM3D_PortLoad, self).attribute_set(v)
        v['isTimeDependent_RHS'] = True
        v['smat_convention'] = '-jwt'
        return v

    def panel1_param(self):
        import wx

        return self.vt.panel_param(self) + [
            ['S-matrix convention', self.smat_convention, 4,
             {'readonly': True, 'choices': ['-jwt', 'jwt']}],
            ['Connected modes', '--', 0,
             {'style': wx.TE_READONLY | wx.BORDER_NONE}],
        ]

    def get_panel1_value(self):
        values = self.vt.get_panel_value(self) + [self.smat_convention]
        if self._global_ns is None:
            return values + ['--']
        try:
            port_idx, expression = self.eval_phys_expr(self.port_id_txt, 'port_id', chk_array=True)
            if expression is None and isinstance(port_idx, np.ndarray) and port_idx.ndim == 1:
                channels = self._get_coupled_channels(port_idx)
                return values + [', '.join(name for _, _, name in channels)]
        except (NameError, SyntaxError, TypeError, ValueError):
            # The port list may be incomplete while the panel is being edited.
            pass
        return values + ['--']

    def import_panel1_value(self, v):
        self.vt.import_panel_value(self, v[:-2])
        self.smat_convention = v[-2]

    def panel1_tip(self):
        return self.vt.panel_tip() + [
            'Time convention of the supplied S-matrix. Choose jwt for exp(+j omega t) '
            'or -jwt for exp(-j omega t).',
            'Outgoing variables in retained-mode order. If Couple only propagating modes '
            'is checked, omit evanescent rows and columns from the supplied S-matrix.',
        ]

    def panel2_param(self):
        return [[None, "Auxiriary varialbe coupling is global",  2,   {}], ]

    def import_panel2_value(self, v):
        pass

    def get_panel2_value(self):
        return [None]

    def panel4_tip(self):
        return None

    def update_param(self):
        self.vt.preprocess_params(self)

    def has_extra_DoF(self, kfes):
        if kfes != 0:
            return False
        return True

    def get_extra_NDoF(self):
        port_idx, ext_drive = self.vt.make_value_or_expression(self, keys=['port_id', 'ext_drive'])
        drive_count = len(ext_drive) if ext_drive is not None else 0
        return len(self._get_coupled_channels(port_idx)) + drive_count

    def postprocess_extra(self, sol, flag, sol_extra):
        name = self.name()
        sol_extra[name] = sol.toarray()

    def check_extra_update(self, mode):
        '''
        mode = 'B' or 'M'
        'M' return True, if M needs to be updated
        'B' return True, if B needs to be updated
        '''
        if self._update_flag:
            if mode == 'B':
                return self.isTimeDependent_RHS
            if mode == 'M':
                return self.isTimeDependent
        return False

    def _find_coupled_ports(self, port_idx):
        from petram.phys.em3d.em3d_port import EM3D_Port

        root_bdr = self.get_root_phys()['Boundary']

        target = []
        for mm in root_bdr.get_children():
            if not mm.enabled:
                continue
            if not isinstance(mm, EM3D_Port):
                continue

            idx = int(mm.port_idx)
            if idx in port_idx:
                k = np.where(port_idx == idx)[0][0]
                target.append((k, mm))

        target.sort(key=lambda item: item[0])
        if [item[0] for item in target] != list(range(len(port_idx))) or not target:
            raise ValueError(f'{self.name()}: each coupled port ID must identify one enabled EM3D port.')
        return target

    def _get_coupled_channels(self, port_idx):
        target = []
        for _, port in self._find_coupled_ports(port_idx):
            names = port.get_probes()
            if not names:
                raise ValueError(f'{self.name()}: coupled port {port.port_idx} has no outgoing modes.')
            target.extend((port, index, name) for index, name in enumerate(names))
        return target

    def _expand_scattering_matrix(self, matrix, channels, drive_count):
        """
        Return the native S-matrix in full retained-mode and external-drive order.
        """
        size = len(channels) + drive_count
        active = list(range(size))
        if self.propagating_only_txt:
            active = []
            for i, (port, index, _) in enumerate(channels):
                if port._port_mode not in port.mode_choices:
                    raise ValueError(f'{self.name()}: Couple only propagating modes requires '
                                     f'an analytical mode on port {port.port_idx}.')
                if port._propagating_modes[index]:
                    active.append(i)
            active.extend(range(len(channels), size))

        count = len(active)
        matrix = np.asarray(matrix)
        if self.smat_convention == 'jwt':
            matrix = matrix.conjugate()
        elif self.smat_convention != '-jwt':
            raise ValueError(f'{self.name()}: S-matrix convention must be "jwt" or "-jwt".')
        one_mode_per_port = all(port.extra_names_len() == 1 for port, _, _ in channels)
        if matrix.size == 1 and (count == 1 or (count > 0 and one_mode_per_port)):
            matrix = np.eye(count)*matrix.item()
        elif count == 0 and matrix.shape == (0,):
            matrix = matrix.reshape(0, 0)
        elif matrix.shape != (count, count):
            raise ValueError(f'{self.name()}: expected a {count} x {count} external S-matrix, '
                             f'got shape {matrix.shape}.')

        expanded = np.zeros((size, size), dtype=matrix.dtype)
        expanded[np.ix_(active, active)] = matrix
        return expanded

    def add_extra_contribution(self, engine, **kwargs):
        """
        Assemble the incoming magnetic columns and the circuit equation.
        """
        dprint1("Add Extra contribution" + str(self._sel_index))
        from mfem.common.chypre import (LF2PyVec,
                                        Array2PyVec,
                                        IdentityPyMat,
                                        HStackPyVec)

        matrix, port_idx, ext_drive = self.vt.make_value_or_expression(
            self, keys=['port_s', 'port_id', 'ext_drive'])
        channels = self._get_coupled_channels(port_idx)
        drive = np.atleast_1d(ext_drive) if ext_drive is not None else np.empty(0)
        matrix = self._expand_scattering_matrix(matrix, channels, len(drive))
        Sright = matrix[:, len(channels):]

        vecs = []
        fes = engine.get_fes(self.get_root_phys(), 0)
        for port, index, _ in channels:
            magnetic_forms = []
            for real in (True, False):
                magnetic = port.magnetic_coefficient(real, amplitude=-1., index=index)
                magnetic = port.restrict_coeff(magnetic, engine, vec=True)
                lf = engine.new_lf(fes)
                lf.AddBoundaryIntegrator(mfem.VectorFEBoundaryTangentLFIntegrator(
                    magnetic, port.intorder_a, port.intorder_b))
                lf.Assemble()
                magnetic_forms.append(lf)
            vecs.append(LF2PyVec(*magnetic_forms))

        vecs.extend([vecs[-1]*0]*len(drive))

        t1 = HStackPyVec(vecs)
        t3 = IdentityPyMat(len(matrix))

        # [B_inc, D_out] - Sleft A_out = Sright D_inc.
        return (t1, None, t3, Array2PyVec(Sright @ drive), True)

    def has_extra_coupling(self):
        '''
        True if it define coupling between Lagrange multipliers
        '''
        return True

    def extra_coupling_names(self):
        '''
        return its own extra_name, and paired (coupled) extra_names
        '''
        port_idx, = self.vt.make_value_or_expression(self, keys=['port_id'])
        return self.extra_DoF_name(), [name for _, _, name in self._get_coupled_channels(port_idx)]

    def get_extra_coupling(self, target_name):
        '''
        [    t2][paired extra]
        [t1    ][extra]
        t1 = (size of extra, size of targert_extra, )
        t2 = (size of target_extra, size of extra, )        
        '''
        matrix, port_idx, ext_drive = self.vt.make_value_or_expression(
            self, keys=['port_s', 'port_id', 'ext_drive'])
        channels = self._get_coupled_channels(port_idx)
        drive_count = len(ext_drive) if ext_drive is not None else 0
        matrix = self._expand_scattering_matrix(matrix, channels, drive_count)
        names2 = [name for _, _, name in channels]
        idx = names2.index(target_name)

        c1 = -matrix[:, [idx]]
        c2 = np.zeros((1, len(matrix)))
        c2[0, idx] = 1

        from petram.helper.densemat2pymat import Densemat2PyMat
        ret1 = Densemat2PyMat(c1)
        ret2 = Densemat2PyMat(c2)

        return ret1, ret2
