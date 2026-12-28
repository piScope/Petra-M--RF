'''

   3D port boundary condition


    2016 5/20  first version only TE modes
'''
from petram.phys.vtable import VtableElement, Vtable
from petram.mfem_config import use_parallel
from petram.phys.phys_const import epsilon0, mu0
from mfem.common.mpi_debug import nicePrint
import sys
import numpy as np

from petram.model import Bdry
from petram.phys.phys_model import Phys
from petram.phys.em2da.em2da_base import EM2Da_Bdry, EM2Da_Domain

from petram.helper.geom import connect_pairs2
from petram.helper.geom import find_circle_center_radius

import petram.debug as debug
dprint1, dprint2, dprint3 = debug.init_dprints('EM3D_Port')


if use_parallel:
    import mfem.par as mfem
    '''
   from mpi4py import MPI
   num_proc = MPI.COMM_WORLD.size
   myid     = MPI.COMM_WORLD.rank
   '''
else:
    import mfem.ser as mfem

'''
  TE Mode (Ephi only)
    Expression are based on Microwave Engineering p122 - p123.
    Note that it consists from two terms
       1)  \int dS W \dot n \times iwH (VectorFETangentIntegrator does this)
       2)  an weighting to evaulate mode amplutude from the E field
           on a boundary


'''

data = (('inc_amp', VtableElement('inc_amp', type='complex',
                                  guilabel='incoming amp',
                                  default=1.0,
                                  tip="amplitude of incoming wave")),
        ('inc_phase', VtableElement('inc_phase', type='float',
                                    guilabel='incoming phase (deg)',
                                    default=0.0,
                                    tip="phase of incoming wave")),
        ('epsilonr', VtableElement('epsilonr', type='complex',
                                   guilabel='epsilonr',
                                   default=1.0,
                                   tip="relative permittivity")),
        ('mur', VtableElement('mur', type='complex',
                              guilabel='mur',
                              default=1.0,
                              tip="relative permeability")),
        ('sigma', VtableElement('sigma', type='complex',
                                guilabel='Conductivity [S/m]',
                                default=0.0,
                                tip='Conductivity of the analytical port medium')),
        ('t_mode', VtableElement('t_mode', type='int', guilabel='m', default=0,
                                 tip='Signed azimuthal harmonic of the adjoining material domains')),)

'''
   E_(name)_rz  :
   E_(name)_phi :
   H_(name)_rz  : Vector (Hphi, Hphi)
   H_(name)_phi : Scalar (nr Hz - nz Hr)

   n x H  = (-nz * Hphi, nr*Hz - nz*Hr, nr * Hphi)
'''
'''
   rectangular wg TE
'''


class E_TE_phi(mfem.PyCoefficient):
    def __init__(self, bdry, real=True, amp=1.0, eps=1.0, mur=1.0):

        self.real = real
        freq, omega = bdry.get_root_phys().get_freq_omega()

        self.a, self.c = bdry.a, bdry.c
        self.a_vec = bdry.a_vec
        self.m, self.n = bdry.mn[0], bdry.mn[1]
        mfem.PyCoefficient.__init__(self)

    def EvalValue(self, x):
        p = np.array(x)
        # x, y is positive (first quadrant)
        xx = np.sqrt(np.sum((p - self.c)**2)) / self.a  # 0 < x < 1
        Ephi = self.m / self.a * \
            np.sin(self.m * np.pi * xx) * (x[0])  # Ephi = -rho Ephi
        if self.real:
            return -Ephi.real
        else:
            return -Ephi.imag


class H_TE_rz(mfem.VectorPyCoefficient):
    def __init__(
            self,
            sdim,
            phase,
            bdry,
            real=True,
            amp=1.0,
            eps=1.0,
            mur=1.0):
        mfem.VectorPyCoefficient.__init__(self, sdim)

        self.real = real
        self.phase = phase  # phase !=0 for incoming wave

        freq, omega = bdry.get_root_phys().get_freq_omega()
        cnorm = bdry.get_root_phys().get_coeff_norm()

        self.a, self.c = bdry.a, bdry.c
        self.a_vec = bdry.a_vec
        self.m, self.n = bdry.mn[0], bdry.mn[1]

        k = omega * np.sqrt(eps * epsilon0 * mur * mu0)
        kc = np.abs(bdry.mn[0] * np.pi / bdry.a)
        if kc > k:
            raise ValueError('Mode does not propagate')
        beta = np.sqrt(k**2 - kc**2)
        dprint1("propagation constant:" + str(beta))

        AA = omega * mur * mu0 * np.pi / kc / kc
        self.AA = omega * beta * np.pi / kc / kc / AA * amp * cnorm

    def EvalValue(self, x):
        p = np.array(x)
        # x, y is positive (first quadrant)
        xx = np.sqrt(np.sum((p - self.c)**2)) / self.a  # 0 < x < 1
        H = 1j * self.AA * self.m / self.a * np.sin(self.m * np.pi * xx)
        H = -H * np.exp(1j * self.phase / 180. * np.pi) * self.a_vec * x[0]
        H = np.array([H[0], 0])
        # return np.array([1,1.])
        if self.real:
            return H.real
        else:
            return H.imag


class H_TE_phi(mfem.PyCoefficient):
    def __init__(self, phase, bdry, real=True, amp=1.0, eps=1.0, mur=1.0):
        mfem.PyCoefficient.__init__(self)

        self.real = real
        self.phase = phase  # phase !=0 for incoming wave

        freq, omega = bdry.get_root_phys().get_freq_omega()
        cnorm = bdry.get_root_phys().get_coeff_norm()

        self.a, self.c = bdry.a, bdry.c
        self.a_vec = bdry.a_vec
        self.m, self.n = bdry.mn[0], bdry.mn[1]

        k = omega * np.sqrt(eps * epsilon0 * mur * mu0)
        kc = np.abs(bdry.mn[0] * np.pi / bdry.a)
        if kc > k:
            raise ValueError('Mode does not propagate')
        beta = np.sqrt(k**2 - kc**2)
        dprint1("propagation constant:" + str(beta))

        AA = omega * mur * mu0 * np.pi / kc / kc * amp
        self.AA = omega * beta * np.pi / kc / kc / AA * cnorm
        self.beta = beta
        self.fac = 1 / mu0 / mur * amp
        '''
        AA = beta/amp/mu
       '''

    def EvalValue(self, x):
        p = np.array(x)
        # x, y is positive (first quadrant)
        xx = np.sqrt(np.sum((p - self.c)**2)) / self.a  # 0 < x < 1
        #H = 1j*self.AA* self.m/self.a*np.sin(self.m*np.pi*xx)
        H = (-1j * self.beta - 1 / x[0]) * self.fac * \
            self.m / self.a * np.sin(self.m * np.pi * xx)
        H = H * np.exp(1j * self.phase / 180. * np.pi)
        if self.real:
            return H.real
        else:
            return H.imag


H_TE_rz = None
E_TE_rz = None


# Ephi mode
class E_Ephi_rz(mfem.VectorPyCoefficient):
    pass


class E_Ephi_phi(mfem.PyCoefficient):
    pass


class H_Ephi_rz(mfem.VectorPyCoefficient):
    pass


class H_Ephi_phi(mfem.PyCoefficient):
    pass


def bdry_constraints():
    return [EM2Da_Port]


class EM2Da_Port(EM2Da_Bdry):
    extra_diagnostic_print = True
    vt = Vtable(data)
    mode_choices = ('Sinusoidal TE', 'Circular(MM)', 'Coax(MM)', 'Parallel-plate(MM)')
    legacy_parameters = ('inc_amp', 'inc_phase', 'epsilonr', 'mur')
    panel_parameters = ('epsilonr', 'mur', 't_mode')

    def __init__(self, mode='TE', mn='0,1', inc_amp='1',
                 inc_phase='0', port_idx=1):
        super(EM2Da_Port, self).__init__(mode=mode,
                                         mn=mn,
                                         inc_amp=inc_amp,
                                         inc_phase=inc_phase,
                                         port_idx=port_idx)
        Phys.__init__(self)

    def attribute_set(self, v):
        super(EM2Da_Port, self).attribute_set(v)
        v['port_idx'] = 1
        v['mode'] = 'TE'
        v['modemn'] = None
        v['mode_settings'] = {}
        v['mn'] = [1, 0]
        v['epsilonr'] = 1.0
        v['mur'] = 1.0
        v['sel_readonly'] = False
        v['sel_index'] = []
        v['isTimeDependent_RHS'] = True
        self.vt.attribute_set(v)
        return v

    def panel1_param(self):
        import wx
        from functools import partial

        legacy = [['Plate order', '', 0, {}]]
        legacy += self.vt.panel_param(self, keys=['inc_amp', 'inc_phase'])
        settings = [{'text': 'Mode', 'choices': list(self.mode_choices)},
                    {'elp': legacy, 'tip': ['Order 1 gives a half-cosine field centered on the aperture. '
                                            'Use a vertical edge with PEC at both ends and m=0.',
                                            None, None]}]
        for choice in self.mode_choices[1:]:
            rows = [[label, '--', 0, {'style': wx.TE_READONLY | wx.BORDER_NONE}]
                    for label in ('Retained modes', 'Excitation modes', 'Powers', 'Phases [deg]')]
            rows += self.vt.panel_param(self, keys=['sigma'])
            rows.append([None, None, 141, {'label': 'Select modes...', 'noexpand': True,
                                          'func': partial(self.on_select_modes, choice)}])
            settings.append({'elp': rows})
        return ([['port id', str(self.port_idx), 0, {}], [None, None, 34, settings]]
                + self.vt.panel_param(self, keys=self.panel_parameters))

    def _mode_settings_for(self, choice):
        return self.mode_settings.get(choice, {'retained': '', 'excitation': {},
                                               'candidate_count': 6})

    def _multimode_panel_value(self, choice):
        from petram.phys.common.rf_portmodes.mode_catalog import is_zero_power

        settings = self._mode_settings_for(choice)
        retained = settings['retained'].split()
        excitation = settings['excitation']
        driven = [label for label in retained if not is_zero_power(excitation[label]['power'])]
        return [' '.join(retained) or '--', ' '.join(driven) or '--',
                '; '.join(excitation[label]['power'] for label in driven) or '--',
                '; '.join(excitation[label]['phase'] for label in driven) or '--',
                *self.vt.get_panel_value(self, keys=['sigma']), None]

    def get_panel1_value(self):
        legacy = [str(self.mn[0])]
        legacy += self.vt.get_panel_value(self, keys=['inc_amp', 'inc_phase'])
        modes = [self.modemn or self.mode_choices[0], legacy]
        modes.extend(self._multimode_panel_value(choice) for choice in self.mode_choices[1:])
        return [str(self.port_idx), modes] + self.vt.get_panel_value(self, keys=self.panel_parameters)

    def import_panel1_value(self, v):
        self.port_idx, modes = v[:2]
        choice, legacy = modes[:2]
        self.modemn = None if choice == self.mode_choices[0] else choice
        if self.modemn is None:
            self.mn = [int(legacy[0]), *self.mn[1:]]
            self.vt.import_panel_value(self, legacy[1:], keys=['inc_amp', 'inc_phase'])
        else:
            branch = modes[1 + self.mode_choices.index(choice)]
            self.vt.import_panel_value(self, branch[-2:-1], keys=['sigma'])
        self.vt.import_panel_value(self, v[2:], keys=self.panel_parameters)

    def _mode(self):
        mode = self.eval_phys_expr(self.t_mode_txt, 't_mode', chk_float=True)[0]
        if not np.isfinite(mode) or int(mode) != mode:
            raise ValueError('The port harmonic m must be an integer.')
        return int(mode)

    def _aperture_harmonic(self, engine, mesh):
        from petram.phys.common.rf_port_geometry import port_boundary_selection

        selection = port_boundary_selection(self, mesh.bdr_attributes.ToList())
        if not selection:
            raise ValueError('Select the port boundary to determine its harmonic.')
        phys = self.get_root_phys()
        engine.assign_sel_index(phys)
        attributes = {mesh.GetAttribute(mesh.GetBdrElementAdjacentElement(i)[0])
                      for i in range(mesh.GetNBE()) if mesh.GetBdrAttribute(i) in selection}
        harmonics = set()
        for attr in sorted(attributes):
            domain = engine.find_domain_by_index(phys, attr, check_enabled=True)
            if domain is None:
                raise ValueError(f'No EM2Da material is assigned to adjacent domain {attr}.')
            mode = domain.eval_phys_expr(domain.t_mode_txt, 't_mode', chk_float=True)[0]
            if not np.isfinite(mode) or int(mode) != mode:
                raise ValueError(f'Adjacent domain {attr} must have an integer harmonic m.')
            harmonics.add(int(mode))
        if len(harmonics) != 1:
            raise ValueError('The port aperture must adjoin domains with one common harmonic m.')
        return harmonics.pop()

    def on_select_modes(self, choice, event):
        import wx
        from ifigure.utils.edit_list import SelectableELP
        from petram.phys.common.rf_port_gui import PortModeDialog
        from petram.phys.common.rf_portmodes.mode_catalog import PortModeCandidate, parse_mode_label

        button = event.GetEventObject()
        parent = button.GetTopLevelParent()
        engine = getattr(parent.GetParent(), 'engine', None)
        try:
            harmonic = self._mode()
            mesh = None if engine is None else engine.get_mesh(mm=self)
            if mesh is not None:
                domain_harmonic = self._aperture_harmonic(engine, mesh)
                if harmonic != domain_harmonic:
                    raise ValueError(f'The port uses m={harmonic}, but the adjoining '
                                     f'material domains use m={domain_harmonic}.')
        except (ValueError, NameError, TypeError, SyntaxError) as error:
            wx.MessageBox(str(error), 'Select port modes', wx.OK | wx.ICON_ERROR, parent=parent)
            return

        def candidates(count):
            labels = ['TEM'] if choice == 'Coax(MM)' and harmonic == 0 else []
            for order in range(1, (count+1)//2+1):
                labels.extend(f'{family}({harmonic},{order})' for family in ('TE', 'TM'))
            return [PortModeCandidate(label) for label in labels[:count]]

        def restriction(candidate):
            mode = parse_mode_label(candidate.label)
            if mode.family == 'TEM':
                if choice != 'Coax(MM)' or harmonic != 0:
                    return 'TEM requires a coaxial aperture with m=0.'
            elif mode.m != harmonic:
                return f'the aperture uses m={harmonic}.'
            return None

        settings = self._mode_settings_for(choice)
        modes = candidates(settings['candidate_count'])
        labels = {mode.label for mode in modes}
        modes.extend(PortModeCandidate(label) for label in settings['retained'].split()
                     if label not in labels)
        dialog = PortModeDialog(parent, modes, settings, title=f'{choice} mode settings (m={harmonic})',
                                candidate_provider=candidates, mode_restriction=restriction,
                                allow_pending=True,
                                diagnostic='Analytical propagation data are pending.')
        try:
            if dialog.ShowModal() == wx.ID_OK:
                self.mode_settings[choice] = dialog.GetValue()
                self.modemn = choice
                selector = button.GetParent()
                while not isinstance(selector, SelectableELP):
                    selector = selector.GetParent()
                branch = selector.elps[self.mode_choices.index(choice)]
                branch.SetValue(self._multimode_panel_value(choice))
                branch.send_event(button, event)
        finally:
            dialog.Destroy()

    def panel4_param(self):
        ll = super(EM2Da_Port, self).panel4_param()
        ll.append(['Varying (in time/for loop) RHS', False, 3, {"text": ""}])
        return ll

    def panel4_tip(self):
        return None

    def import_panel4_value(self, value):
        super(EM2Da_Port, self).import_panel4_value(value[:-1])
        self.isTimeDependent_RHS = value[-1]

    def get_panel4_value(self):
        value = super(EM2Da_Port, self).get_panel4_value()
        value.append(self.isTimeDependent_RHS)
        return value

    def verify_setting(self):
        if self.modemn is not None:
            return False, 'Analytical EM2Da port assembly is pending', self.modemn
        if self.isTimeDependent_RHS:
            flag = True
        else:
            flag = False
        return flag, 'Varying RHS is not set', 'This potntially causes an error with PortScan. Set it Time/NL Dep. panel '

    def update_param(self):
        self.update_inc_amp_phase()

    def update_inc_amp_phase(self):
        '''
        set parameter
        '''
        try:
            self.inc_amp = self.eval_phys_expr(
                str(self.inc_amp_txt), 'inc_amp')[0]
            self.inc_phase = self.eval_phys_expr(
                str(self.inc_phase_txt), 'inc_phase', chk_float=True)[0]
        except BaseException:
            raise ValueError("Cannot evaluate amplitude/phase to float number")

    def preprocess_params(self, engine):
        if self.modemn is not None:
            raise ValueError(f'{self.modemn}: analytical EM2Da port assembly is pending.')
        if self._mode() != 0:
            raise ValueError('Sinusoidal TE requires m=0.')
        # find normal (outward) vector...
        mesh = engine.get_emesh(mm=self)
        fespace = engine.fespaces[self.get_root_phys().dep_vars[0]]
        nbe = mesh.GetNBE()
        ibe = np.array([i for i in range(nbe)
                        if mesh.GetBdrElement(i).GetAttribute() ==
                        self._sel_index[0]])
        dprint1("idb", ibe)
        el = mesh.GetBdrElement(ibe[0])
        Tr = fespace.GetBdrElementTransformation(ibe[0])
        rules = mfem.IntegrationRules()
        ir = rules.Get(el.GetGeometryType(), 1)
        Tr.SetIntPoint(ir.IntPoint(0))
        nor = mfem.Vector(2)
        mfem.CalcOrtho(Tr.Jacobian(), nor)

        self.norm = nor.GetDataArray().copy()
        self.norm = self.norm / np.sqrt(np.sum(self.norm**2))

        dprint1("Normal Vector " + list(self.norm).__repr__())

        # find rectangular shape

        edges = np.array([mesh.GetBdrElementEdges(i)[0]
                          for i in ibe]).flatten()
        d = {}
        for x in edges:
            d[x] = x in d
        edges = [x for x in d.keys() if not d[x]]
        ivert = [mesh.GetEdgeVertices(x) for x in edges]
        ivert = connect_pairs2(ivert)[0]

        vv = np.vstack([mesh.GetVertexArray(i) for i in ivert])
        self.ctr = (vv[0] + vv[-1]) / 2.0
        dprint1("Center " + list(self.ctr).__repr__())

    # rectangular port
        self.a_vec = (vv[0] - vv[-1])
        self.a = np.sqrt(np.sum(self.a_vec**2))
        self.a_vec /= self.a
        self.c = vv[-1]
        dprint1("Cornor " + self.c.__repr__())
        dprint1("Edge  " + self.a.__repr__())
        dprint1("Edge Vec." + list(self.a_vec).__repr__())

        Erz, Ephi = self.get_e_coeff_cls()
        Hrz, Hphi = self.get_h_coeff_cls()

        if self.mode == 'TE':
            dprint1("E field pattern")
            c1 = Ephi(self, real=True)
            c2 = Hphi(0.0, self, real=False)
            for p in vv:
                dprint1(p.__repr__() + ' : ' + c1.EvalValue(p).__repr__())
            dprint1("H field pattern")
            for p in vv:
                dprint1(p.__repr__() + ' : ' + c2.EvalValue(p).__repr__())

    def get_h_coeff_cls(self):
        m = sys.modules[__name__]
        c1 = getattr(m, 'H_' + self.mode + '_rz')
        c2 = getattr(m, 'H_' + self.mode + '_phi')
        return c1, c2

    def get_e_coeff_cls(self):
        m = sys.modules[__name__]
        c1 = getattr(m, 'E_' + self.mode + '_rz')
        c2 = getattr(m, 'E_' + self.mode + '_phi')
        return c1, c2

    def has_lf_contribution(self, kfes):
        self.vt.preprocess_params(self, keys=self.legacy_parameters)
        inc_amp, inc_phase, eps, mur = self.vt.make_value_or_expression(
            self, keys=self.legacy_parameters)
        if kfes == 1:
            if self.mode == 'TE':
                return inc_amp != 0
            elif self.mode == 'Ephi':
                return inc_amp != 0
        elif kfes == 0:
            if self.mode == 'TE':
                return inc_amp != 0
            elif self.mode == 'Ephi':
                return False
        else:
            return False

    def add_lf_contribution(self, engine, b, real=True, kfes=0):
        if real:
            dprint1("Add LF contribution(real)" + str(self._sel_index))
        else:
            dprint1("Add LF contribution(imag)" + str(self._sel_index))

        self.vt.preprocess_params(self, keys=self.legacy_parameters)
        inc_amp, inc_phase, eps, mur = self.vt.make_value_or_expression(
            self, keys=self.legacy_parameters)

        Hrz, Hphi = self.get_h_coeff_cls()
        inc_wave = inc_amp * np.exp(1j * inc_phase / 180. * np.pi)
        # inc_wave = inc_amp * np.exp(-1j*inc_phase/180.*np.pi)  # original...
        #assert False, "when you use for the first time, the sign must be checked...)"
        phase = np.angle(inc_wave) * 180 / np.pi
        amp = np.abs(inc_wave)

#        if (kfes == 0 and self.mode == 'TE'):  # E~phi B ~rz
#            coeff = Hrz(2, phase, self, real = real, amp = amp)
#            self.add_integrator(engine, 'inc_amp', coeff,
#                                b.AddBoundaryIntegrator,
#                                mfem.VectorFEDomainLFIntegrator)
#                                mfem.VectorFEBoundaryTangentLFIntegrator)
        if (kfes == 1 and self.mode == 'TE'):  # E~phi B ~rz
            coeff = Hphi(phase, self, real=real, amp=amp, eps=eps, mur=mur)
            self.add_integrator(engine, 'inc_amp', coeff,
                                b.AddBoundaryIntegrator,
                                mfem.BoundaryLFIntegrator)

        else:
            pass

    def has_extra_DoF(self, kfes):
        if self.mode == 'TE' and kfes == 1:
            return True
        return False

    def get_extra_NDoF(self):
        return 1

    def extra_DoF_name2(self, kfes=0):
        '''
        default DoF name
        '''
        if self.mode == 'TE' and kfes == 1:
            return self.get_root_phys().dep_vars[1]+"_port"+str(self.port_idx)

        assert False, "should not come here"

    def get_probes(self):
        if self.mode == 'TE':
            return [self.get_root_phys().dep_vars[1]+"_port"+str(self.port_idx), ]
        else:
            return []

    def postprocess_extra(self, sol, flag, sol_extra):
        name = self.name() + '_' + str(self.port_idx)
        sol_extra[name] = sol.toarray()

    def add_extra_contribution(self, engine, **kwargs):
        from mfem.common.chypre import LF2PyVec

        kfes = kwargs.pop('kfes', 0)
        dprint1("Add Extra contribution" + str(self._sel_index))

        self.vt.preprocess_params(self, keys=self.legacy_parameters)
        inc_amp, inc_phase, eps, mur = self.vt.make_value_or_expression(
            self, keys=self.legacy_parameters)

        Erz, Ephi = self.get_e_coeff_cls()
        Hrz, Hphi = self.get_h_coeff_cls()
        fes = engine.get_fes(self.get_root_phys(), kfes)

        '''
        if (kfes == 0 and self.mode == 'TE'):
           lf1 = engine.new_lf(fes)
           Ht = Hrz(2, 0.0, self, real = True)
           Ht = self.restrict_coeff(Ht, engine, vec = True)
           intg =  mfem.VectorFEDomainLFIntegrator(Ht)
           #intg = mfem.VectorFEBoundaryTangentLFIntegrator(Ht)
           lf1.AddBoundaryIntegrator(intg)
           lf1.Assemble()
           lf1i = engine.new_lf(fes)
           Ht = Hrz(2, 0.0, self, real = False)
           Ht = self.restrict_coeff(Ht, engine, vec = True)
           intg =  mfem.VectorFEDomainLFIntegrator(Ht)
           #intg = mfem.VectorFEBoundaryTangentLFIntegrator(Ht)
           lf1i.AddBoundaryIntegrator(intg)
           lf1i.Assemble()

           from mfem.common.chypre import LF2PyVec
           v1 = LF2PyVec(lf1, lf1i)
           v1 *= -1
           # output formats of InnerProduct
           # are slightly different in parallel and serial
           # in serial numpy returns (1,1) array, while in parallel
           # MFEM returns a number. np.sum takes care of this.
           return (v1, None, None, None, False)
        '''
        if (kfes == 1 and self.mode == 'TE'):

            lf1 = engine.new_lf(fes)
            Ht = Hphi(0.0, self, real=True, eps=eps, mur=mur)
            Ht = self.restrict_coeff(Ht, engine)
            intg = mfem.BoundaryLFIntegrator(Ht)
            lf1.AddBoundaryIntegrator(intg)
            lf1.Assemble()

            lf1i = engine.new_lf(fes)
            Ht = Hphi(0.0, self, real=False, eps=eps, mur=mur)
            Ht = self.restrict_coeff(Ht, engine)
            intg = mfem.BoundaryLFIntegrator(Ht)
            lf1i.AddBoundaryIntegrator(intg)
            lf1i.Assemble()

            from mfem.common.chypre import LF2PyVec, PyVec2PyMat, Array2PyVec, IdentityPyMat

            v1 = LF2PyVec(lf1, lf1i)
            #v1 *= -1

            lf2 = engine.new_lf(fes)
            Et = Ephi(self, real=True, eps=eps, mur=mur)
            Et = self.restrict_coeff(Et, engine)
            intg = mfem.DomainLFIntegrator(Et)
            lf2.AddBoundaryIntegrator(intg)
            lf2.Assemble()

            x = engine.new_gf(fes)
            x.Assign(0.0)
            arr = self.get_restriction_array(engine)
            x.ProjectBdrCoefficient(Et, arr)

            weight = mfem.InnerProduct(engine.x2X(x), engine.b2B(lf2))
            v2 = LF2PyVec(lf2, None, horizontal=True)
            v2 *= -1 / weight / 2.0

            #x  = LF2PyVec(x, None)
            # output formats of InnerProduct
            # are slightly different in parallel and serial
            # in serial numpy returns (1,1) array, while in parallel
            # MFEM returns a number. np.sum takes care of this.
            #tmp = np.sum(v2.dot(x))
            #v2 *= -1/tmp/2.

            t4 = np.array([[inc_amp * np.exp(1j * inc_phase / 180. * np.pi)]])

            # convert to a matrix form
            v1 = PyVec2PyMat(v1)
            v2 = PyVec2PyMat(v2.transpose())
            t4 = Array2PyVec(t4)
            t3 = IdentityPyMat(1, diag=-1)

            v2 = v2.transpose()

            # return (None, v2, t3, t4, True)
            return (v1, v2, t3, t4, True)
