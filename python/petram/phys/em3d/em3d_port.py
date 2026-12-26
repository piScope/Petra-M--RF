from petram.phys.em3d.em3d_compatibility import migrate_port_0
from petram.phys.vtable import VtableElement, Vtable
from petram.phys.common.rf_port_geometry import (analyze_geom_norm_ref,
                                                 analyze_rect_geom,
                                                 analyze_circular_geom)

from petram.phys.em3d.em3d_base import EM3D_Bdry, EM3D_Domain
from petram.phys.phys_model import Phys
from petram.model import Bdry
from petram.mfem_config import use_parallel
'''

   3D port boundary condition


    2016 5/20  first version only TE modes
'''

import numpy as np

import petram.debug as debug
dprint1, dprint2, dprint3 = debug.init_dprints('EM3D_Port')


if use_parallel:
    import mfem.par as mfem
    from mfem.common.mpi_debug import nicePrint
    from petram.helper.mpi_recipes import *
else:
    import mfem.ser as mfem
    nicePrint = dprint1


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
        ('sigma', VtableElement('sigma', type='complex', guilabel='sigma [S/m]',
                                default=0., tip="port medium conductivity")),)


def bdry_constraints():
    return [EM3D_Port]


class EM3D_Port(EM3D_Bdry):
    extra_diagnostic_print = True
    vt = Vtable(data)

    def __init__(self, mode='TE', mn=(1, 0), inc_amp='1',
                 inc_phase='0', port_idx=1):
        super(EM3D_Port, self).__init__(mode=mode,
                                        mn=mn,
                                        inc_amp=inc_amp,
                                        inc_phase=inc_phase,
                                        port_idx=port_idx)
        self._omega_before = None

    def extra_DoF_name(self):
        return self.get_root_phys().dep_vars[0] + "_port_" + str(self.port_idx)

    def get_probes(self):
        if self.fixed_total_field:
            return []

        return [self.extra_DoF_name2(i) for i in range(self.extra_names_len())]

    def extra_has_crosscoupling(self):
        return self._port_mode in self.multimode_defaults

    def extra_names_len(self):
        return len(self._retained_labels())

    def extra_DoF_name2(self, index=0):
        name = self.extra_DoF_name()
        if self._port_mode in self.multimode_defaults:
            label = self._retained_labels()[index]
            suffix = label.replace('(', '_').replace(',', '_').replace(')', '').replace('-', 'm')
            name += '_' + suffix
        return name

    def attribute_set_0(self, v):
        v['port_idx'] = 1
        v['mode'] = 'TE'
        v['mn'] = [1, 0]
        v['inc_amp_txt'] = '1.0'
        v['inc_phase_txt'] = '0.0'
        v['inc_amp'] = 1.0
        v['inc_phase'] = 0.0
        v['epsilonr'] = 1.0
        v['mur'] = 1.0
        v['sel_readonly'] = False
        v['sel_index'] = []
        v['isTimeDependent_RHS'] = True
        v['ref_pt'] = '1'
        v['fixed_total_field'] = False
        v['intorder_a'] = 2
        v['intorder_b'] = 2
        return v

    def attribute_set_1(self, v):
        v = self.attribute_set_0({})
        v['modemn'] = None
        v['mode_settings'] = {}
        v['sigma_txt'] = '0.0'
        del v['mode']
        del v['mn']
        return v

    compatibility_steps = {1: (('modemn', 'mode_settings'), migrate_port_0)}

    def retired_attributes(self):
        retired = super().retired_attributes()
        if retired and self.modemn is None:
            # Retain settings for legacy modes whose mappings are still pending.
            return retired - {'mode', 'mn'}
        return retired

    @property
    def _port_mode(self):
        return self.mode if self.modemn is None else self.modemn

    mode_choices = ('Rect(TE10)', 'Parallel-plate(TEM)', 'Coax(TEM)',
                    'Rect(MM)', 'Parallel-plate(MM)', 'Coax(MM)', 'Circular(MM)')
    fundamental_modes = {'Rect(TE10)': ('TE', (1, 0)),
                         'Parallel-plate(TEM)': ('TEM', (0, 0)),
                         'Coax(TEM)': ('Coax(TEM)', (0, 0))}
    multimode_defaults = {'Rect(MM)': ('TE', (1, 0)),
                          'Parallel-plate(MM)': ('TEM', (0, 0)),
                          'Coax(MM)': ('TEM', (0, 0)),
                          'Circular(MM)': ('TE', (1, 1))}

    def _panel_mode_choice(self):
        """
        Present current settings without converting saved mode identifiers.
        """
        if self._port_mode in self.mode_choices:
            return self._port_mode
        if self._port_mode == 'TE':
            return 'Rect(TE10)' if tuple(self.mn) == (1, 0) else 'Rect(MM)'
        return {'TM': 'Rect(MM)', 'TEM': 'Parallel-plate(TEM)',
                'Circular(TE)': 'Circular(MM)'}[self._port_mode]

    def _mode_panel_param(self, choice):
        """
        Build the controls for one fundamental or multimode choice.
        """
        import wx
        from functools import partial
        from petram.phys.common.rf_port_gui import PortForwardPowerSummary, PortPowerPanel

        forward_power = partial(self._panel_forward_power, choice)

        if choice in self.fundamental_modes:
            power = self.vt.panel_param(self, keys=['inc_amp'])
            power[0][0] = 'Power'
            phase = self.vt.panel_param(self, keys=['inc_phase'])[0]
            phase[0] = 'Phase [deg]'
            return [[None, None, 99, {'UI': PortPowerPanel, 'elp': power,
                                    'forward_power': forward_power}],
                    phase,
                    [None, self.fixed_total_field, 3, {'text': 'Fixed excitation'}]]

        labels = ('Retained modes', 'Excitation modes', 'Powers',
                  'Real forward [W]', 'Phases [deg]')
        rows = [[label, '--', 0, {'style': wx.TE_READONLY | wx.BORDER_NONE}]
                for label in labels]
        rows[3] = ['Real forward [W]', '--', 99, {'UI': PortForwardPowerSummary,
                                                'forward_power': forward_power}]
        rows.append([None, None, 141, {'label': 'Select modes...', 'noexpand': True,
                                      'func': partial(self.on_select_modes, choice)}])
        return rows

    def _mode_settings_for(self, choice):
        """
        Return staged settings or seed the dialog from the current single mode.
        """
        from copy import deepcopy

        if choice in self.mode_settings:
            return deepcopy(self.mode_settings[choice])
        family, indices = self.multimode_defaults[choice]
        if self.modemn is None and choice == self._panel_mode_choice():
            indices = tuple(self.mn)
            if self._port_mode in ('TE', 'TM', 'Circular(TE)'):
                family = 'TM' if self._port_mode == 'TM' else 'TE'
        label = family if family == 'TEM' else f'{family}({indices[0]},{indices[1]})'
        power, phase = self.vt.get_panel_value(self, keys=['inc_amp', 'inc_phase'])
        return {'retained': label,
                'excitation': {label: {'power': str(power), 'phase': str(phase)}},
                'candidate_count': None}

    def _multimode_panel_value(self, choice):
        """
        Format summaries from mode identities rather than dialog row numbers.
        """
        from petram.phys.common.rf_portmodes.mode_catalog import is_zero_power

        settings = self._mode_settings_for(choice)
        retained = settings['retained'].split()
        excitation = settings['excitation']
        incoming = [label for label in retained if not is_zero_power(excitation[label]['power'])]
        return [' '.join(retained) or '--', ' '.join(incoming) or '--',
                '; '.join(excitation[label]['power'] for label in incoming) or '--', '--',
                '; '.join(excitation[label]['phase'] for label in incoming) or '--', None]

    def _forward_power_text(self, candidate, expression):
        if candidate.forward_fraction is None:
            return '--'
        try:
            power = abs(complex(self.eval_phys_expr(str(expression), 'incident power')[0]))
        except (ArithmeticError, ValueError, NameError, TypeError, SyntaxError):
            return '--'
        return f'{power*candidate.forward_fraction:.6g}' if np.isfinite(power) else '--'

    def _panel_forward_power(self, choice, widget):
        from petram.phys.common.rf_portmodes.mode_catalog import analyze_portmodes

        if self._port_mode != choice or self._global_ns is None:
            return '--'
        owner = widget.GetTopLevelParent().GetParent()
        engine = getattr(owner, 'engine', None)
        mesh = None if engine is None else engine.get_mesh(mm=self)
        if mesh is None or hasattr(mesh, 'GetComm'):
            return '--'
        try:
            labels = self._retained_labels()
            _, _, candidates = analyze_portmodes(self, mesh, labels=labels)
        except (ArithmeticError, ValueError, NameError, TypeError, SyntaxError):
            return '--'
        if choice in self.fundamental_modes:
            power, = self.vt.get_panel_value(self, keys=['inc_amp'])
            return self._forward_power_text(candidates[0], power)

        excitation = self.mode_settings[choice]['excitation']
        return '; '.join(f"{mode.label}: {self._forward_power_text(mode, excitation[mode.label]['power'])}"
                         for mode in candidates)

    def on_select_modes(self, choice, event):
        """
        Commit dialog edits only after OK, then update the active subpanel.
        """
        import wx
        from ifigure.utils.edit_list import SelectableELP
        from petram.phys.common.rf_port_gui import PortModeDialog
        from petram.phys.common.rf_portmodes.mode_catalog import (
            PortModeCandidate, analyze_mode_candidates, analyze_portmodes,
            enumerate_mode_candidates,
        )

        button = event.GetEventObject()
        selector = button.GetParent()
        while not isinstance(selector, SelectableELP):
            selector = selector.GetParent()
        parent = button.GetTopLevelParent()
        settings = self._mode_settings_for(choice)
        labels = settings['retained'].split()
        candidates = [PortModeCandidate(label) for label in labels]

        # The model editor is owned by the viewer, whose serial engine holds
        # the already loaded mesh for this physics model.
        engine = getattr(parent.GetParent(), 'engine', None)
        mesh = None if engine is None else engine.get_mesh(mm=self)
        provider = None
        diagnostic = None
        if mesh is None:
            diagnostic = 'Load the mesh to calculate port mode candidates.'
        elif hasattr(mesh, 'GetComm'):
            diagnostic = 'Load a serial viewer mesh to calculate port mode candidates.'
        else:
            try:
                geometry, parameters, _ = analyze_portmodes(self, mesh, labels=(), choice=choice)
                catalog = enumerate_mode_candidates(geometry, parameters, settings['candidate_count'])
            except (ValueError, NameError, TypeError, SyntaxError) as error:
                diagnostic = str(error)
            else:
                known = {mode.label for mode in catalog}
                for mode in candidates:
                    if mode.label not in known:
                        try:
                            catalog.extend(analyze_mode_candidates(geometry, parameters, [mode.label]))
                        except ValueError:
                            catalog.append(mode)
                candidates = catalog

                def provider(count):
                    return enumerate_mode_candidates(geometry, parameters, count)

        dialog = PortModeDialog(parent, candidates, settings, title=f'{choice} mode settings',
                                candidate_provider=provider, diagnostic=diagnostic,
                                forward_power=self._forward_power_text)
        try:
            if dialog.ShowModal() == wx.ID_OK:
                self.mode_settings[choice] = dialog.GetValue()
                self.modemn = choice
                self.fixed_total_field = False
                branch = selector.elps[self.mode_choices.index(choice)]
                branch.SetValue(self._multimode_panel_value(choice))
                branch.send_event(button, event)
        finally:
            dialog.Destroy()

    def on_show_mode(self, event):
        """
        Preview the incident field in a WaveViewer owned by piScope.
        """
        import wx
        from petram.phys.em3d.em3d_port_preview import (open_incident_viewer, 
                                                        plot_incident_fields,
                                                        sample_incident_fields)

        editor = event.GetEventObject().GetTopLevelParent()
        main_viewer = editor.GetParent()
        viewer = None

        refinement = 4
        
        try:
            editor.import_selected_panel_value()
            mesh = main_viewer.engine.get_mesh(mm=self)
            if mesh is None or hasattr(mesh, 'GetComm'):
                raise ValueError('Load a serial viewer mesh to preview port excitation.')
            
            fields = sample_incident_fields(self, mesh, refinement) 

            viewer = open_incident_viewer()
            plot_incident_fields(self, fields, 
                                 main_viewer=main_viewer, viewer=viewer)
            
        except (ValueError, NameError, TypeError, SyntaxError) as error:
            if viewer is not None:
                viewer.onCloseDeleteBook()
            wx.MessageBox(str(error), 'Show mode', wx.OK | wx.ICON_ERROR, parent=editor)

    def panel1_param(self):
        fixed_tip = ("Apply the incident mode as a boundary source and omit the "
                     "outgoing-mode equation. Use when reflection at this port is negligible.")
        settings = [{'text': 'Mode', 'choices': list(self.mode_choices)}]
        for choice in self.mode_choices:
            branch = {'elp': self._mode_panel_param(choice)}
            if choice in self.fundamental_modes:
                branch['tip'] = [None, None, fixed_tip]
            settings.append(branch)
        return ([['port id', str(self.port_idx), 0, {}],
                 [None, None, 34, settings],
                 ['ref. pt.', self.ref_pt, 0, {}]] +
                self.vt.panel_param(self, keys=['epsilonr', 'mur', 'sigma']) +
                [['int. order (a, b)', '', 0, {}],
                 [None, None, 141, {'label': 'Show inc. mode', 'noexpand': True,
                                    'func': self.on_show_mode}]])

    def get_panel1_value(self):
        power, phase, epsilonr, mur, sigma = self.vt.get_panel_value(self)
        selected = self._panel_mode_choice()
        values = [selected]
        for choice in self.mode_choices:
            if choice in self.fundamental_modes:
                values.append([[power, '--'], phase, self.fixed_total_field])
                continue
            values.append(self._multimode_panel_value(choice))
        return [str(self.port_idx), values, self.ref_pt, epsilonr, mur, sigma,
                f'{self.intorder_a},{self.intorder_b}', None]

    def import_panel1_value(self, v):
        choice = v[1][0]
        previous = self._panel_mode_choice()
        branch = v[1][1+self.mode_choices.index(choice)]
        self.port_idx, self.ref_pt = v[0], v[2]
        self.vt.import_panel_value(self, v[3:6], keys=['epsilonr', 'mur', 'sigma'])
        if choice in self.fundamental_modes:
            self.modemn = choice
            self.vt.import_panel_value(self, [branch[0][0], branch[1]],
                                      keys=['inc_amp', 'inc_phase'])
            self.fixed_total_field = branch[2]
        elif choice != previous:
            self.modemn = choice
            self.fixed_total_field = False
        self.intorder_a, self.intorder_b = [int(x) for x in v[6].split(',')]

    def panel1_tip(self):
        return [
            'ID of port. This has to be unique among all ports',
            'Select a fundamental preset or a multimode port',
            'Reference point defining the angular orientation of circular/coaxial ports',
            'Relative permittivity of the port medium',
            'Relative permeability of the port medium',
            'Conductivity of the port medium in S/m',
            'Integration order for magnetic-field port integrals: a*p + b, where p '
            'is the polynomial order. Enter integers a,b (default: 2,2).',
            'Animate the total incident field on the selected aperture'
        ]

    def panel4_param(self):
        ll = super(EM3D_Port, self).panel4_param()
        ll.append(['Varying (in time/for loop) RHS', False, 3, {"text": ""}])
        return ll

    def panel4_tip(self):
        return None

    def import_panel4_value(self, value):
        super(EM3D_Port, self).import_panel4_value(value[:-1])
        self.isTimeDependent_RHS = value[-1]

    def get_panel4_value(self):
        value = super(EM3D_Port, self).get_panel4_value()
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

        '''
        self.update_inc_amp_phase()

    def update_inc_amp_phase(self):
        try:
            self.inc_amp = self.eval_phys_expr(str(self.inc_amp_txt),  'inc_amp')[0]
            self.inc_phase = self.eval_phys_expr(str(self.inc_phase_txt), 'inc_phase', chk_float = True)[0]
        except:
            raise ValueError("Cannot evaluate amplitude/phase to float number")
        '''

    def _retained_labels(self):
        if self._port_mode in self.fundamental_modes:
            family, indices = self.fundamental_modes[self._port_mode]
            return ('TEM' if family in ('TEM', 'Coax(TEM)') else
                    f'{family}({indices[0]},{indices[1]})',)
        if self._port_mode not in self.multimode_defaults:
            return (None,)

        settings = self.mode_settings.get(self._port_mode)
        labels = () if settings is None else tuple(settings['retained'].split())
        if not labels:
            raise ValueError('Accept at least one retained mode before assembling an analytical EM3D port.')
        if len(set(labels)) != len(labels):
            raise ValueError('An analytical EM3D port cannot retain the same mode twice.')
        if self.fixed_total_field and len(labels) != 1:
            raise ValueError('Fixed excitation requires exactly one retained EM3D port mode.')
        return labels

    def _incident_amplitudes(self):
        if self._port_mode in self.multimode_defaults:
            excitation = self.mode_settings[self._port_mode]['excitation']
            powers, phases = zip(*[
                (self.eval_phys_expr(excitation[label]['power'], 'incident power')[0],
                 self.eval_phys_expr(excitation[label]['phase'], 'incident phase', chk_float=True)[0])
                for label in self._retained_labels()])
        else:
            self.vt.preprocess_params(self)
            power, phase = self.vt.make_value_or_expression(self, keys=['inc_amp', 'inc_phase'])
            powers, phases = [power], [phase]

        wave = np.asarray(powers)*np.exp(1j*np.deg2rad(phases))
        return np.sqrt(np.abs(wave))*np.exp(1j*np.angle(wave))

    def set_scan_excitation(self, power, phase=None):
        """
        Apply the scanner drive to the single assembled channel.
        """
        if self._port_mode in self.multimode_defaults:
            labels = self._retained_labels()
            if len(labels) != 1:
                raise ValueError('PortScan currently supports one retained EM3D mode per port.')
            label = labels[0]
            settings = self._mode_settings_for(self._port_mode)
            excitation = settings['excitation'][label]
            excitation['power'] = str(power)
            if phase is not None:
                excitation['phase'] = str(phase)
            self.mode_settings[self._port_mode] = settings
        else:
            self.inc_amp_txt = str(power)
            if phase is not None:
                self.inc_phase_txt = str(phase)

    def preprocess_params(self, engine):
        mesh = engine.get_emesh(mm=self)
        if self._port_mode in self.mode_choices:
            from petram.phys.common.rf_portmode import analytical_port_coefficients
            from petram.phys.common.rf_portmodes.common import generate_portprofile
            from petram.phys.common.rf_portmodes.mode_catalog import analyze_portmodes, parse_mode_label

            labels = self._retained_labels()
            geometry, parameters, candidates = analyze_portmodes(self, mesh, labels=labels)
            cnorm = self.get_root_phys().get_coeff_norm()
            self._port_coefficients = [
                analytical_port_coefficients(
                    generate_portprofile(geometry, parse_mode_label(label), parameters), cnorm)
                for label in labels]
            self._propagating_modes = tuple(candidate.propagating for candidate in candidates)
            self._projection_rows = None
            return

        sigma, = self.vt.get_panel_value(self, keys=['sigma'])
        if self.eval_phys_expr(str(sigma), 'sigma')[0] != 0:
            raise ValueError('Port conductivity requires an analytical mode choice.')
        nbe = mesh.GetNBE()
        ibe = np.array([i for i in range(nbe)
                        if mesh.GetBdrElement(i).GetAttribute() ==
                        self._sel_index[0]])

        norm, rptx = analyze_geom_norm_ref(mesh, ibe, self.ref_pt)
        self.norm = norm

        dprint1("Normal Vector " + str(self.norm))
        dprint1("Ref. Point" + str(rptx))

        if str(self._port_mode).upper().strip() in ['TE', 'TM', 'TEM']:
            geom_data, vv = analyze_rect_geom(self, mesh, ibe, norm)
            self.a = geom_data["a"]
            self.a_vec = geom_data["a_vec"]
            self.b = geom_data["b"]
            self.b_vec = geom_data["b_vec"]
            self.c = geom_data["c"]
            dprint1("Long Edge  " + self.a.__repr__())
            dprint1("Long Edge Vec." + list(self.a_vec).__repr__())
            dprint1("Short Edge  " + self.b.__repr__())
            dprint1("Short Edge Vec." + list(self.b_vec).__repr__())

        elif self._port_mode == 'Circular(TE)':
            geom_data, vv = analyze_circular_geom(mesh, ibe, norm, rptx)
            self.a = geom_data["a"]
            self.ctr = geom_data["ctr"]
            self.ax1 = geom_data["ax1"]
            self.ax2 = geom_data["ax2"]
        else:
            assert False, "unknown mode"

        C_Et, C_jwHt = self.get_coeff_cls()

        self.vt.preprocess_params(self)
        eps, mur = self.vt.make_value_or_expression(self, keys=['epsilonr', 'mur'])
        dprint1("E field pattern", eps, mur)
        Et = C_Et(3, self, real=True, eps=eps, mur=mur,
                  m=self.mn[0], n=self.mn[1])
        for p in vv:
            dprint1(p.__repr__() + ' : ' + Et.EvalValue(p).__repr__())
        dprint1("H field pattern")
        cnorm = self.get_root_phys().get_coeff_norm()
        Ht = C_jwHt(3, self, real=False, eps=eps, mur=mur, cnorm=cnorm,
                    m=self.mn[0], n=self.mn[1])
        for p in vv:
            dprint1(p.__repr__() + ' : ' + Ht.EvalValue(p).__repr__())

    def get_coeff_cls(self):
        from petram.phys.common.rf_portmode import get_portmode_coeff_cls

        return get_portmode_coeff_cls(self._port_mode)

    def _electric_coefficient(self, real, index=0):
        if self._port_mode in self.mode_choices:
            electric, _ = self._port_coefficients[index]
            return electric.real if real else electric.imag

        electric, _ = self.get_coeff_cls()
        eps, mur = self.vt.make_value_or_expression(self, keys=['epsilonr', 'mur'])
        return electric(3, self, real=real, eps=eps, mur=mur, m=self.mn[0], n=self.mn[1])

    def magnetic_coefficient(self, real, amplitude=1., index=0):
        if self._port_mode in self.mode_choices:
            _, magnetic = self._port_coefficients[index]
            if amplitude == 1.:
                return magnetic.real if real else magnetic.imag
            alpha, beta = ((amplitude.real, -amplitude.imag) if real
                           else (amplitude.imag, amplitude.real))
            return mfem.VectorSumCoefficient(magnetic.real, magnetic.imag, alpha, beta)

        _, magnetic = self.get_coeff_cls()
        eps, mur = self.vt.make_value_or_expression(self, keys=['epsilonr', 'mur'])
        cnorm = self.get_root_phys().get_coeff_norm()
        return magnetic(3, self, real=real, eps=eps, mur=mur, amp=abs(amplitude),
                        phase=np.rad2deg(np.angle(amplitude)), cnorm=cnorm,
                        m=self.mn[0], n=self.mn[1])

    def has_lf_contribution(self, kfes):
        return kfes == 0 and np.any(self._incident_amplitudes())

    def add_lf_contribution(self, engine, b, real=True, kfes=0):
        for index, amplitude in enumerate(self._incident_amplitudes()):
            if amplitude == 0:
                continue
            Ht = self.magnetic_coefficient(real, amplitude, index)
            Ht = self.restrict_coeff(Ht, engine, vec=True)
            intg = mfem.VectorFEBoundaryTangentLFIntegrator(
                Ht, self.intorder_a, self.intorder_b)
            b.AddBoundaryIntegrator(intg)

    def has_extra_DoF(self, kfes):
        if self.fixed_total_field:
            return False
        if kfes != 0:
            return False
        return True

    def get_extra_NDoF(self):
        if self.fixed_total_field:
            return 0
        return 1

    def is_extra_RHSonly(self):
        return True

    def postprocess_extra(self, sol, flag, sol_extra):
        if self.fixed_total_field:
            return

        name = self.name() + '_' + str(self.port_idx)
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

    def _assemble_projection(self, engine, fes):
        """
        Assemble discrete trace tests P and projected trial traces, then solve G X = P.
        """
        dprint1("Assembling projectio matrix")

        rows = []
        traces = []
        restriction = self.get_restriction_array(engine)
        for index in range(self.extra_names_len()):
            row_parts = []
            trace_parts = []
            for real in (True, False):
                electric = self._electric_coefficient(real, index)
                electric = self.restrict_coeff(electric, engine, vec=True)
                lf = engine.new_lf(fes)
                lf.AddBoundaryIntegrator(mfem.VectorFEDomainLFIntegrator(electric))
                lf.Assemble()
                row_parts.append(engine.b2B(lf).GetDataArray().copy())

                trace = engine.new_gf(fes)
                trace.Assign(0.0)
                trace.ProjectBdrCoefficientTangent(electric, restriction)
                trace_parts.append(engine.x2X(trace).GetDataArray().copy())

            rows.append(row_parts[0] - 1j*row_parts[1])
            traces.append(trace_parts[0] + 1j*trace_parts[1])

        rows = np.asarray(rows)
        gram = rows @ np.asarray(traces).T
        if use_parallel:
            gram = np.sum(allgather(gram), axis=0)

        try:
            return np.linalg.solve(gram, rows)
        except np.linalg.LinAlgError as exc:
            raise ValueError(f'{self.name()}: retained port traces are linearly dependent on this mesh.') from exc

    def add_extra_contribution(self, engine, extra_name=None, **kwargs):
        from mfem.common.chypre import Array2PyVec, IdentityPyMat, LF2PyVec, PyVec2PyMat

        dprint1("Add Extra contribution" + str(self._sel_index))

        fes = engine.get_fes(self.get_root_phys(), 0)
        index = 0 if extra_name is None else self.get_probes().index(extra_name)
        if self._port_mode in self.mode_choices:
            if self._projection_rows is None:
                self._projection_rows = self._assemble_projection(engine, fes)
            row = self._projection_rows[index]
        else:
            row = self._assemble_projection(engine, fes)[index]

        magnetic_forms = []
        for real in (True, False):
            magnetic = self.magnetic_coefficient(real, index=index)
            magnetic = self.restrict_coeff(magnetic, engine, vec=True)
            lf = engine.new_lf(fes)
            lf.AddBoundaryIntegrator(mfem.VectorFEBoundaryTangentLFIntegrator(
                magnetic, self.intorder_a, self.intorder_b))
            lf.Assemble()
            magnetic_forms.append(lf)
        column = PyVec2PyMat(LF2PyVec(*magnetic_forms))

        # Each named scalar block is one row of b - G^{-1} P u = -a.
        if use_parallel:
            from mfem.common.chypre import CHypreVec
            projection = CHypreVec(-row.real.copy(), -row.imag.copy())
        else:
            projection = -row.reshape(-1, 1)

        projection = PyVec2PyMat(projection).transpose()
        rhs = Array2PyVec(np.array([-self._incident_amplitudes()[index]]))

        '''
-        Format of extar  (t2 is returnd as vertical(transposed) matrix)
-        [M,  t1]   [  ]
-        [      ] = [  ]
-        [t2, t3]   [t4]
        '''
        return column, projection, IdentityPyMat(1), rhs, True
