'''

   3D port array boundary condition


   TE Mode
    Expression are based on Microwave Engineering p122 - p123.
    Note that it consists from two terms
       1)  \int dS W \dot n \times iwH (VectorFETangentIntegrator does this)
       2)  an weighting to evaulate mode amplutude from the E field
           on a boundary
   TEM Mode
       E is parallel to the periodic edge
       Mode number is ignored (of course)

   About sign of port phasing.
       positive phasing means the incoming wave appears later (phase delay)
       at the port

    2020 7/20  generated from portarray
'''
from petram.phys.common.rf_portmode import analytical_port_coefficients
from petram.phys.common.rf_portmodes.common import (
    PortMode, PortParameters, analyze_portgeometry, generate_portprofile)
from petram.phys.common.rf_portmodes.geom_parallel_plate import analyze_portsetup
from petram.phys.em3d.em3d_base import EM3D_Bdry
from petram.phys.phys_model import Phys
from petram.phys.vtable import VtableElement, Vtable
from mfem.common.chypre import (LF2PyVec,
                                Array2PyVec,
                                IdentityPyMat,
                                HStackPyVec)
from petram.mfem_config import use_parallel

from itertools import cycle
import numpy as np

import petram.debug as debug
dprint1, dprint2, dprint3 = debug.init_dprints('EM3D_PortArray')

if use_parallel:
    import mfem.par as mfem
    from mfem.common.mpi_debug import nicePrint
    from petram.helper.mpi_recipes import *

else:
    import mfem.ser as mfem
    nicePrint = dprint1


data = (('inc_amp', VtableElement('inc_amp',
                                  type='array',
                                  guilabel='incoming amp',
                                  default=0.0,
                                  tip="amplitude of incoming wave")),
        ('inc_phase', VtableElement('inc_phase',
                                    type='float',
                                    guilabel='incoming phase (deg)',
                                    default=0.0,
                                    tip="phase of incoming wave")),
        ('inc_dphase', VtableElement('inc_dphase',
                                     type='float',
                                     guilabel='phase progression (deg)',
                                     default=0.0,
                                     tip="phase progression of incoming wave")),
        ('epsilonr', VtableElement('epsilonr',
                                   type='complex',
                                   guilabel='epsilonr',
                                   default=1.0,
                                   tip="relative permittivity")),
        ('mur', VtableElement('mur',
                              type='complex',
                              guilabel='mur',
                              default=1.0,
                              tip="relative permeability")),)


def bdry_constraints():
    return [EM3D_PortArray]


class EM3D_PortArray(EM3D_Bdry):
    extra_diagnostic_print = True    
    vt = Vtable(data)

    def __init__(self, mode='TE', mn='0,1', inc_amp='1',
                 inc_phase='0', inc_dphase='90', port_idx=1):
        super(EM3D_PortArray, self).__init__(mode=mode,
                                             mn=mn,
                                             inc_amp=inc_amp,
                                             inc_phase=inc_phase,
                                             inc_dphase=inc_dphase,
                                             port_idx=port_idx)
        Phys.__init__(self)

    def extra_DoF_name(self):
        p1 = int(self.port_idx)
        p2 = len(self._sel_index)
        txt = str(p1) + '_' + str(p2)
        return self.get_root_phys().dep_vars[0] + "_port_" + txt

    def get_probes(self):
        p1 = int(self.port_idx)
        p2 = len(self._sel_index)
        txt = str(p1) + '_' + str(p2)
        return [self.get_root_phys().dep_vars[0] + "_port_" + txt]

    def attribute_set(self, v):
        super(EM3D_PortArray, self).attribute_set(v)
        v['port_idx'] = 1
        v['mode'] = 'TE'
        v['mn'] = [1, 0]
        v['inc_amp_txt'] = '1.0'
        v['inc_phase_txt'] = '0.0'
        v['inc_dphase_txt'] = '90.0'
        v['inc_amp'] = 1.0
        v['inc_phase'] = 0.0
        v['inc_dphase'] = 0.0
        v['epsilonr'] = 1.0
        v['mur'] = 1.0
        v['sel_readonly'] = False
        v['sel_index'] = []
        v['isTimeDependent_RHS'] = True
        v['ref_pt'] = '1'        
        return v

    def panel1_param(self):
        return ([["port group id", str(self.port_idx), 0, {}],
                 ["mode", self.mode, 4, {"readonly": True,
                                         "choices": ["TE", "TEM", "Coax(TEM)"]}],
                 ["m/n", ','.join(str(x) for x in self.mn), 0, {}], 
                 ["ref. pt.", "", 0, {}],] +                
                self.vt.panel_param(self))

    def get_panel1_value(self):
        return ([str(self.port_idx),
                 self.mode, ','.join(str(x) for x in self.mn),
                 self.ref_pt] +
                self.vt.get_panel_value(self))

    def import_panel1_value(self, v):
        self.port_idx = v[0]
        self.mode = v[1]
        self.mn = [int(x) for x in v[2].split(',')]
        self.ref_pt = v[3]        
        self.vt.import_panel_value(self, v[4:])

    def panel4_param(self):
        ll = super(EM3D_PortArray, self).panel4_param()
        ll.append(['Varying (in time/for loop) RHS', False, 3, {"text": ""}])
        return ll

    def panel4_tip(self):
        return None

    def import_panel4_value(self, value):
        super(EM3D_PortArray, self).import_panel4_value(value[:-1])
        self.isTimeDependent_RHS = value[-1]

    def get_panel4_value(self):
        value = super(EM3D_PortArray, self).get_panel4_value()
        value.append(self.isTimeDependent_RHS)
        return value

    def verify_setting(self):
        if self.isTimeDependent_RHS:
            flag = True
        else:
            flag = False
        return flag, 'Varying RHS is not set', 'This potntially causes an error with PortScan. Set it Time/NL Dep. panel '

    def update_param(self):
        self.vt.preprocess_params(self)
        inc_amp, inc_phase, inc_dphase, eps, mur = self.vt.make_value_or_expression(
            self)

        '''
        self.update_inc_amp_phase()

    def update_inc_amp_phase(self):
        try:
            self.inc_amp = self.eval_phys_expr(
                str(self.inc_amp_txt),  'inc_amp')[0]
            self.inc_phase = self.eval_phys_expr(
                str(self.inc_phase_txt), 'inc_phase', chk_float = True)[0]
        except:
            raise ValueError("Cannot evaluate amplitude/phase to float number")
        '''

    def preprocess_params(self, engine):
        mesh = engine.get_emesh(mm=self)
        phys = self.get_root_phys()
        _, omega = phys.get_freq_omega()
        cnorm = phys.get_coeff_norm()
        self.vt.preprocess_params(self)
        epsilonr, mur = self.vt.make_value_or_expression(self, keys=['epsilonr', 'mur'])

        mode = self.mode.strip()
        if mode == 'TEM':
            choice, channel = 'Parallel-plate(TEM)', PortMode('TEM', 0, 0)
        elif mode == 'Coax(TEM)':
            choice, channel = 'Coax(TEM)', PortMode('TEM', 0, 0)
        elif mode.upper() == 'TE':
            choice, channel = 'Rect(MM)', PortMode('TE', *self.mn)
        else:
            raise ValueError(f'Unsupported port array mode {mode!r}.')

        coefficients = []
        for attr in self._sel_index:
            phase = 0.
            if mode == 'TEM':
                geometry, pair = analyze_portsetup(self, mesh, selection=[attr])
                phase = np.deg2rad(float(pair.eval_phys_expr(pair.dphase_txt, 'dphase')[0]))
            else:
                geometry = analyze_portgeometry(self, mesh, choice=choice, selection=[attr])
            parameters = PortParameters(omega=omega, epsilonr=epsilonr, mur=mur,
                                        floquet_phase=phase)
            profile = generate_portprofile(geometry, channel, parameters)
            coefficients.append(analytical_port_coefficients(profile, cnorm))
        self._port_coefficients = coefficients

    def has_lf_contribution(self, kfes):
        return kfes == 0 and np.any(self._incident_amplitudes())

    def _incident_amplitudes(self):
        self.vt.preprocess_params(self)
        power, phase, dphase = self.vt.make_value_or_expression(
            self, keys=['inc_amp', 'inc_phase', 'inc_dphase'])
        powers = np.atleast_1d(power)
        count = len(self._sel_index)
        if len(powers) == 1:
            powers = np.full(count, powers[0])
        elif len(powers) != count:
            raise ValueError('Port array requires one incident power per aperture or one shared power.')

        phases = np.empty(count)
        increments = cycle(np.atleast_1d(dphase))
        for index in range(count):
            phases[index] = phase
            phase += next(increments)
        wave = powers * np.exp(1j * np.deg2rad(phases))
        return np.sqrt(np.abs(wave)) * np.exp(1j * np.angle(wave))

    def add_lf_contribution(self, engine, b, real=True, kfes=0):
        for attr, (_, magnetic), amplitude in zip(
                self._sel_index, self._port_coefficients, self._incident_amplitudes()):
            if amplitude == 0:
                continue
            alpha, beta = ((amplitude.real, -amplitude.imag) if real
                           else (amplitude.imag, amplitude.real))
            coefficient = mfem.VectorSumCoefficient(magnetic.real, magnetic.imag, alpha, beta)
            coefficient = self.restrict_coeff(coefficient, engine, vec=True, idx=[attr])
            b.AddBoundaryIntegrator(mfem.VectorFEBoundaryTangentLFIntegrator(coefficient, 2, 2))

    def has_extra_DoF(self, kfes):
        if kfes != 0:
            return False
        return True

    def get_extra_NDoF(self):
        return len(self._sel_index)
        # (in future) must be number of modes on this port...

    def is_extra_RHSonly(self):
        return True

    def postprocess_extra(self, sol, flag, sol_extra):
        name = self.name() + '_' + str(self.port_idx)
        sol_extra[name] = sol.toarray()

    def _assemble_aperture(self, engine, attr, coefficients):
        electric, magnetic = coefficients
        fes = engine.get_fes(self.get_root_phys(), 0)
        magnetic_forms = []
        electric_forms = []
        traces = []
        for e_part, h_part in ((electric.real, magnetic.real), (electric.imag, magnetic.imag)):
            h_part = self.restrict_coeff(h_part, engine, vec=True, idx=[attr])
            magnetic_form = engine.new_lf(fes)
            magnetic_form.AddBoundaryIntegrator(
                mfem.VectorFEBoundaryTangentLFIntegrator(h_part, 2, 2))
            magnetic_form.Assemble()
            magnetic_forms.append(magnetic_form)

            e_part = self.restrict_coeff(e_part, engine, vec=True, idx=[attr])
            electric_form = engine.new_lf(fes)
            electric_form.AddBoundaryIntegrator(mfem.VectorFEDomainLFIntegrator(e_part))
            electric_form.Assemble()
            electric_forms.append(electric_form)
            traces.append(e_part)

        lf2r, lf2i = electric_forms
        Etr, Eti = traces
        arr = self.get_restriction_array(engine, idx=[attr])

        xr = engine.new_gf(fes)
        xr.Assign(0.0)
        xr.ProjectBdrCoefficientTangent(Etr, arr)
        xi = engine.new_gf(fes)
        xi.Assign(0.0)
        xi.ProjectBdrCoefficientTangent(Eti, arr)

        et = engine.x2X(xr).GetDataArray() + \
                1j * engine.x2X(xi).GetDataArray()

        vec = engine.b2B(lf2r).GetDataArray() - \
                1j * engine.b2B(lf2i).GetDataArray()  # complex conjugate

        weight = np.sum(et.dot(vec))
        if use_parallel:
            weight = np.sum(allgather(weight))

        column = LF2PyVec(*magnetic_forms)

        lf2i *= -1
        row = LF2PyVec(lf2r, lf2i, horizontal=True)
        row *= -1. / weight
        return column, row.transpose()

    def add_extra_contribution(self, engine, **kwargs):
        aperture_blocks = [
            self._assemble_aperture(engine, attr, coefficients)
            for attr, coefficients in zip(self._sel_index, self._port_coefficients)
        ]
        columns, rows = zip(*aperture_blocks)
        diagonal = IdentityPyMat(len(self._sel_index))
        rhs = Array2PyVec(-self._incident_amplitudes())
        return HStackPyVec(columns), HStackPyVec(rows).transpose(), diagonal, rhs, True
