"""
Analytical modal excitation and termination for an EM2D parallel-plate guide.
"""
from functools import partial

import numpy as np

from petram.phys.common.em_base import incident_amplitude_from_power
from petram.phys.common.rf_port_2d_assembly import RFPort2DAssembly
from petram.phys.common.rf_port_geometry import _port_collect, port_boundary_selection
from petram.phys.common.rf_portmode import analytical_port_coefficients_2d, generate_portprofile_2d
from petram.phys.common.rf_portmodes.common import PortParameters
from petram.phys.common.rf_portmodes.geom_parallel_plate import analyze_portsetup_2d
from petram.phys.common.rf_portmodes.mode_catalog import (
    PortModeCandidate, analyze_mode_candidates, enumerate_mode_candidates,
    is_zero_power, parse_mode_label,
)
from petram.phys.em2d.em2d_base import EM2D_Bdry
from petram.phys.vtable import Vtable, VtableElement


def bdry_constraints():
    return [EM2D_Port]


class EM2D_Port(RFPort2DAssembly, EM2D_Bdry):
    extra_diagnostic_print = True
    mode_choices = ('Parallel-plate(MM)', 'Floquet(MM)')
    _mode_kinds = {'Parallel-plate(MM)': 'plate', 'Floquet(MM)': 'periodic_line'}
    vt = Vtable((
        ('epsilonr', VtableElement('epsilonr', type='complex', guilabel='epsilonr',
                                   default=1.,
                                   tip='Relative permittivity.')),
        ('mur', VtableElement('mur', type='complex', guilabel='mur',
                              default=1.,
                              tip='Relative permeability.')),
        ('sigma', VtableElement('sigma', type='complex', guilabel='sigma',
                                default=0.,
                                tip='Conductivity [S/m]')),
        ('kz', VtableElement('kz', type='float', guilabel='kz',
                             default=0.,
                             tip='Out-of-plane wave number [1/m].')),
    ))

    def attribute_set(self, values):
        super().attribute_set(values)
        values['port_idx'] = 1
        values['modemn'] = None
        values['mode_settings'] = {'retained': '', 'excitation': {}, 'candidate_count': None}
        values['isTimeDependent_RHS'] = True
        self.vt.attribute_set(values)
        return values

    def on_created_in_tree(self):
        super().on_created_in_tree()
        self.modemn = self.mode_choices[0]

    def panel1_param(self):
        import wx

        settings = [{'text': 'Mode', 'choices': list(self.mode_choices)}]
        for choice in self.mode_choices:
            rows = [[label, '--', 0, {'style': wx.TE_READONLY | wx.BORDER_NONE}]
                    for label in ('Retained modes', 'Excitation modes', 'Powers [W/m]', 'Phases [deg]')]
            rows.append([None, None, 141, {'label': 'Select modes...', 'noexpand': True,
                                          'func': partial(self.on_select_modes, choice)}])
            settings.append({'elp': rows, 'tip': [
                'Outgoing channels retained for termination, including evanescent modes.',
                'Retained channels with nonzero incident drive.',
                'Configured incident power per unit length for each driven mode.',
                'Configured incident phase for each driven mode.',
                'Select retained channels and edit their incident drives.',
            ]})
        return ([['port id', str(self.port_idx), 0, {}], [None, None, 34, settings]]
                + self.vt.panel_param(self))

    def panel1_tip(self):
        return [
            'Port ID used to select and order ports in PortScan.',
            'Choose PEC parallel plates or a translated Floquet pair.',
        ] + self.vt.panel_tip()

    def get_panel1_value(self):
        selected = self.modemn or self.mode_choices[0]
        modes = [selected] + [self._mode_panel_value() for _ in self.mode_choices]
        return [str(self.port_idx), modes] + self.vt.get_panel_value(self)

    def import_panel1_value(self, values):
        self.port_idx = values[0]
        self.modemn = values[1][0]
        self.vt.import_panel_value(self, values[2:])

    def _mode_panel_value(self):
        labels = self.mode_settings['retained'].split()
        excitation = self.mode_settings['excitation']
        driven = [label for label in labels if not is_zero_power(excitation[label]['power'])]
        return [' '.join(labels) or '--', ' '.join(driven) or '--',
                '; '.join(excitation[label]['power'] for label in driven) or '--',
                '; '.join(excitation[label]['phase'] for label in driven) or '--', None]

    def panel4_param(self):
        return super().panel4_param() + [['Varying (in time/for loop) RHS', False, 3, {'text': ''}]]

    def import_panel4_value(self, values):
        super().import_panel4_value(values[:-1])
        self.isTimeDependent_RHS = values[-1]

    def get_panel4_value(self):
        return super().get_panel4_value() + [self.isTimeDependent_RHS]

    def verify_setting2(self, engine):
        try:
            mesh = engine.get_mesh(mm=self)
            if mesh is None or self._global_ns is None:
                self._validate_mode_settings()
            else:
                self._validate_aperture(engine, mesh)
        except (ArithmeticError, ValueError, NameError, TypeError, SyntaxError) as error:
            return False, 'Invalid EM2D port setting', str(error)
        return True, '', ''

    def _validate_mode_settings(self):
        from petram.phys.em2d.em2d_floquet import EM2D_Floquet
        from petram.phys.em2d.em2d_pec import EM2D_PEC

        kz = self._port_kz()
        kind = self._mode_kind(self.modemn) if self.modemn is not None else None
        self._validate_modes(self._retained_labels(), kind, kz)
        if kind is not None:
            wall_type = EM2D_PEC if kind == 'plate' else EM2D_Floquet
            if not any(isinstance(node, wall_type) for node in self.get_root_phys().walk_enabled()):
                raise ValueError(self._mode_boundary_requirement(self.modemn))

    def on_select_modes(self, choice, event):
        import wx
        from ifigure.utils.edit_list import SelectableELP
        from petram.phys.common.rf_port_gui import PortModeDialog

        button = event.GetEventObject()
        parent = button.GetTopLevelParent()
        engine = getattr(parent.GetParent(), 'engine', None)
        mesh = None if engine is None else engine.get_mesh(mm=self)
        retained = self.mode_settings['retained'].split()
        candidates = []
        provider = None
        diagnostic = None
        title = f'EM2D {choice} modes'
        if mesh is None or hasattr(mesh, 'GetComm'):
            diagnostic = 'Load a serial viewer mesh to calculate port mode candidates.'
        else:
            try:
                geometry, parameters, kz = self._analyze_aperture(engine, mesh, choice=choice)
            except (ArithmeticError, ValueError, NameError, TypeError, SyntaxError) as error:
                diagnostic = str(error)
            else:
                title += f' (kz = {kz:g} 1/m)'
                def candidates_for_count(count):
                    rows = enumerate_mode_candidates(geometry, parameters, count, kz=kz)
                    known = {row.label for row in rows}
                    for label in retained:
                        if label in known:
                            continue
                        try:
                            rows.extend(analyze_mode_candidates(geometry, parameters, [label], kz=kz))
                        except ValueError:
                            rows.append(PortModeCandidate(label))
                    return rows
                provider = candidates_for_count
                candidates = provider(self.mode_settings['candidate_count'])
        if provider is None:
            candidates = [PortModeCandidate(label) for label in retained]

        def restriction(candidate):
            if provider is not None:
                try:
                    self._check_mode(parse_mode_label(candidate.label), geometry.kind, kz)
                except ValueError as error:
                    return str(error)
            return None

        def forward_power(candidate, expression):
            if candidate.forward_fraction is None:
                return '--'
            try:
                power = abs(complex(self.eval_phys_expr(expression, 'incident power per metre')[0]))
            except (ArithmeticError, ValueError, NameError, TypeError, SyntaxError):
                return '--'
            return f'{power*candidate.forward_fraction:.6g}'

        dialog = PortModeDialog(parent, candidates, self.mode_settings, title=title,
                                candidate_provider=provider, diagnostic=diagnostic, forward_power=forward_power,
                                mode_restriction=restriction, power_unit='W/m')
        try:
            if dialog.ShowModal() == wx.ID_OK:
                accepted = dialog.GetValue()
                kept = [label for label in retained if label in accepted['excitation']]
                accepted['retained'] = ' '.join(dict.fromkeys(kept + accepted['retained'].split()))
                self.mode_settings = accepted
                self.modemn = choice
                selector = button.GetParent()
                while not isinstance(selector, SelectableELP):
                    selector = selector.GetParent()
                branch = selector.elps[self.mode_choices.index(choice)]
                branch.SetValue(self._mode_panel_value())
                branch.send_event(button, event)
        finally:
            dialog.Destroy()

    def set_scan_excitation(self, power, phase=None, *, mode_index=0):
        """
        Drive the selected channel in W/m and clear the other drives.
        """
        selected = self._retained_labels()[mode_index]
        excitation = {label: {**drive, 'power': str(power if label == selected else 0.)}
                      for label, drive in self.mode_settings['excitation'].items()}
        if phase is not None:
            excitation[selected]['phase'] = str(phase)
        self.mode_settings = {**self.mode_settings, 'excitation': excitation}

    def extra_DoF_name2(self, kfes=0):
        field = self.get_root_phys().dep_vars[0]
        label = self._retained_labels()[kfes]
        suffix = label.translate(str.maketrans({'(': '_', ',': '_', ')': '', '-': 'm'}))
        return f'{field}_port_{self.port_idx}_{suffix}'

    def preprocess_params(self, engine):
        mesh = engine.get_emesh(mm=self)
        geometry, parameters, kz, modes, candidates = self._validate_aperture(
            engine, mesh, selection=set(self._sel_index))
        profiles = [generate_portprofile_2d(geometry, mode, parameters, kz=kz) for mode in modes]
        cnorm = self.get_root_phys().get_coeff_norm()
        self._propagating_modes = tuple(candidate.propagating for candidate in candidates)
        self._outgoing_coefficients = [
            analytical_port_coefficients_2d(profile, cnorm) for profile in profiles]
        self._projection_tests = [electric for electric, _ in self._outgoing_coefficients]
        self._incoming_coefficients = None
        self._projection_rows = None
        self._incident_projection = None

    def _validate_aperture(self, engine, mesh, *, selection=None):
        geometry, parameters, kz = self._analyze_aperture(engine, mesh, selection=selection)
        labels = self._retained_labels()
        modes = self._validate_modes(labels, geometry.kind, kz)
        candidates = analyze_mode_candidates(geometry, parameters, labels, kz=kz)
        at_cutoff = [candidate.label for candidate in candidates if candidate.at_cutoff]
        if at_cutoff:
            raise ValueError('Retained modes at exact cutoff: ' + ', '.join(at_cutoff))
        return geometry, parameters, kz, modes, candidates

    def _validate_modes(self, labels, kind, kz):
        modes = [parse_mode_label(label) for label in labels]
        if kind is not None:
            for mode in modes:
                self._check_mode(mode, kind, kz)
        return modes

    @staticmethod
    def _check_mode(mode, kind, kz):
        if kind == 'periodic_line':
            if mode.family not in ('TE', 'TM') or mode.m != 0:
                raise ValueError('A Floquet aperture uses TE(0,l) or TM(0,l).')
            return
        if mode.family == 'TEM':
            if kz is not None and kz != 0:
                raise ValueError('Use TE(0,0) at nonzero kz.')
        elif mode.m < 0 or mode.n != 0 or (mode.m == 0 and (mode.family == 'TM' or kz == 0)):
            raise ValueError('Choose TE(p,0) or TM(p,0) with positive plate order p.')

    @classmethod
    def _mode_kind(cls, choice):
        try:
            return cls._mode_kinds[choice]
        except KeyError:
            raise ValueError(f'Unknown EM2D port mode {choice!r}.') from None

    @classmethod
    def _mode_boundary_requirement(cls, choice):
        if cls._mode_kind(choice) == 'plate':
            return 'Parallel-plate(MM) requires PEC walls at both ends of the aperture.'
        return 'Floquet(MM) requires opposite sides of one translated Floquet pair.'

    def _port_kz(self):
        value = str(self.kz_txt)
        if not value.strip():
            raise ValueError('Enter the port kz [1/m].')
        if self._global_ns is None:
            try:
                kz = float(value)
            except ValueError:
                # A model can be checked before its parameter namespace is built.
                return None
        else:
            kz, expression = self.eval_phys_expr(value, 'port kz', chk_float=True)
            if expression is not None:
                raise ValueError('Port kz must be a finite real number.')
        if not np.isfinite(kz):
            raise ValueError('Port kz must be a finite real number.')
        return kz

    def _analyze_aperture(self, engine, mesh, *, selection=None, choice=None):
        from petram.phys.em2d.em2d_vac import EM2D_Vac

        phys = self.get_root_phys()
        if selection is None:
            selection = port_boundary_selection(self, mesh.bdr_attributes.ToList())
            if not selection:
                raise ValueError('Select an exterior port edge.')
            engine.assign_sel_index(phys)
        geometry, phase = analyze_portsetup_2d(self, mesh, selection=selection)
        choice = self.modemn if choice is None else choice
        if choice is not None and geometry.kind != self._mode_kind(choice):
            raise ValueError(self._mode_boundary_requirement(choice))

        def adjacent_attributes():
            return {mesh.GetAttribute(mesh.GetBdrElementAdjacentElement(i)[0])
                    for i in range(mesh.GetNBE()) if mesh.GetBdrAttribute(i) in selection}

        attributes = set().union(*_port_collect(mesh, adjacent_attributes))
        wave_numbers = set()
        for attribute in sorted(attributes):
            material = engine.find_domain_by_index(phys, attribute, check_enabled=True)
            if material is None:
                raise ValueError(f'Assign a material to port-adjacent domain {attribute}.')
            if material.has_pml():
                raise ValueError('The port aperture must adjoin unstretched material.')
            expression = material.Nz_txt if isinstance(material, EM2D_Vac) else material.kz_txt
            kz = material.eval_phys_expr(expression, 'kz', chk_float=True)[0]
            if not np.isfinite(kz):
                raise ValueError('The port requires a finite real kz.')
            wave_numbers.add(kz)
        if len(wave_numbers) != 1:
            raise ValueError('The aperture must adjoin domains with a common kz.')

        kz = wave_numbers.pop()
        port_kz = self._port_kz()
        if not np.isclose(port_kz, kz, rtol=1.e-12, atol=0.):
            raise ValueError(f'Port kz={port_kz:g} 1/m must match the adjoining domain kz={kz:g} 1/m.')

        _, omega = phys.get_freq_omega()
        values = self.vt.get_panel_value(self, keys=('epsilonr', 'mur', 'sigma'))
        epsilonr, mur, sigma = [complex(self.eval_phys_expr(str(value), name)[0])
                                for value, name in zip(values, ('epsilonr', 'mur', 'sigma'))]
        if not (np.isfinite(omega) and omega > 0 and np.all(np.isfinite([epsilonr, mur, sigma]))):
            raise ValueError('Port analysis requires positive frequency and finite materials.')
        parameters = PortParameters(omega=omega, epsilonr=epsilonr, mur=mur,
                                    sigma=sigma, floquet_phase=phase)
        return geometry, parameters, kz

    def _retained_labels(self):
        labels = tuple(self.mode_settings['retained'].split())
        if not labels or len(set(labels)) != len(labels):
            raise ValueError('Select at least one retained mode and retain each mode only once.')
        return labels

    def _incident_amplitude(self, label):
        drive = self.mode_settings['excitation'][label]
        power = self.eval_phys_expr(drive['power'], 'incident power per metre')[0]
        phase = self.eval_phys_expr(drive['phase'], 'incident phase', chk_float=True)[0]
        return incident_amplitude_from_power(power, phase)

    def _field_spaces(self):
        return (0, 1)
