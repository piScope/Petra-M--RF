"""
Port boundary condition for the axisymmetric Maxwell model.
"""
import numpy as np

from petram.mfem_config import use_parallel
from petram.phys.common.em_base import incident_amplitude_from_power
from petram.phys.em2da.em2da_base import EM2Da_Bdry
from petram.phys.vtable import VtableElement, Vtable

import petram.debug as debug
dprint1, dprint2, dprint3 = debug.init_dprints('EM3D_Port')

if use_parallel:
    import mfem.par as mfem
else:
    import mfem.ser as mfem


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


def bdry_constraints():
    return [EM2Da_Port]


class EM2Da_Port(EM2Da_Bdry):
    extra_diagnostic_print = True
    vt = Vtable(data)
    mode_choices = ('Sinusoidal TE', 'Circular(MM)', 'Coax(MM)', 'Parallel-plate(MM)')
    panel_parameters = ('epsilonr', 'mur', 'sigma', 't_mode')

    def attribute_set(self, v):
        super(EM2Da_Port, self).attribute_set(v)
        v['port_idx'] = 1
        v['mode'] = 'TE'
        v['modemn'] = None
        v['mode_settings'] = {}
        v['sinusoidal_power_input'] = False
        v['mn'] = [1, 0]
        v['epsilonr'] = 1.0
        v['mur'] = 1.0
        v['sel_readonly'] = False
        v['sel_index'] = []
        v['isTimeDependent_RHS'] = True
        self.vt.attribute_set(v)
        return v

    def on_created_in_tree(self):
        super().on_created_in_tree()
        self.sinusoidal_power_input = True

    def panel1_param(self):
        import wx
        from functools import partial

        single = [['Plate order', '', 0, {}]]
        single += self.vt.panel_param(self, keys=['inc_amp', 'inc_phase'])
        drive_tip = 'Incident electric field amplitude from the saved model.'
        if self.sinusoidal_power_input:
            single[1][0] = 'Incident power [W]'
            drive_tip = 'Incident power using the unit complex-power magnitude normalization.'
        settings = [{'text': 'Mode', 'choices': list(self.mode_choices)},
                    {'elp': single, 'tip': ['Order 1 gives a half-cosine field centered on the aperture. '
                                            'Use a vertical edge with PEC at both ends.',
                                            drive_tip, None]}]
        for choice in self.mode_choices[1:]:
            rows = [[label, '--', 0, {'style': wx.TE_READONLY | wx.BORDER_NONE}]
                    for label in ('Retained modes', 'Excitation modes', 'Powers', 'Phases [deg]')]
            rows.append([None, None, 141, {'label': 'Select modes...', 'noexpand': True,
                                          'func': partial(self.on_select_modes, choice)}])
            settings.append({'elp': rows})
        return ([['port id', str(self.port_idx), 0, {}], [None, None, 34, settings]]
                + self.vt.panel_param(self, keys=self.panel_parameters))

    def _mode_settings_for(self, choice):
        return self.mode_settings.get(choice, {'retained': '', 'excitation': {},
                                               'candidate_count': None})

    def _multimode_panel_value(self, choice):
        from petram.phys.common.rf_portmodes.mode_catalog import is_zero_power

        settings = self._mode_settings_for(choice)
        retained = settings['retained'].split()
        excitation = settings['excitation']
        driven = [label for label in retained if not is_zero_power(excitation[label]['power'])]
        return [' '.join(retained) or '--', ' '.join(driven) or '--',
                '; '.join(excitation[label]['power'] for label in driven) or '--',
                '; '.join(excitation[label]['phase'] for label in driven) or '--', None]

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
        self.vt.import_panel_value(self, v[2:], keys=self.panel_parameters)

    def _mode(self):
        mode = self.eval_phys_expr(self.t_mode_txt, 't_mode', chk_float=True)[0]
        if not np.isfinite(mode) or int(mode) != mode:
            raise ValueError('The port harmonic m must be an integer.')
        return int(mode)

    def _aperture_harmonic(self, engine, mesh, selection):
        from petram.phys.common.rf_port_geometry import _port_collect

        phys = self.get_root_phys()

        def adjacent_attributes():
            return {mesh.GetAttribute(mesh.GetBdrElementAdjacentElement(i)[0])
                    for i in range(mesh.GetNBE()) if mesh.GetBdrAttribute(i) in selection}

        attributes = set().union(*_port_collect(mesh, adjacent_attributes))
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

    def _analyze_aperture(self, engine, mesh, choice, harmonic, *, selection=None):
        """
        Analyze the same aperture and material settings for the dialog and solver.
        """
        from petram.phys.common.rf_port_geometry import port_boundary_selection
        from petram.phys.common.rf_portmodes import geom_circular, geom_coax, geom_parallel_plate
        from petram.phys.common.rf_portmodes.common import PortParameters

        phys = self.get_root_phys()
        if selection is None:
            selection = port_boundary_selection(self, mesh.bdr_attributes.ToList())
            if not selection:
                raise ValueError('Select the port boundary to calculate mode candidates.')
            engine.assign_sel_index(phys)

        if choice == 'Coax(MM)':
            analyzer = geom_coax.analyze_portgeometry_2da
        elif choice == 'Circular(MM)':
            analyzer = geom_circular.analyze_portgeometry_2da
        else:
            analyzer = geom_parallel_plate.analyze_portgeometry_2da
        geometry = analyzer(self, mesh, selection=selection)
        domain_harmonic = self._aperture_harmonic(engine, mesh, selection)
        if harmonic != domain_harmonic:
            raise ValueError(f'The port uses m={harmonic}, but its adjoining domains use m={domain_harmonic}.')

        _, omega = phys.get_freq_omega()
        keys = ('epsilonr', 'mur', 'sigma')
        expressions = self.vt.get_panel_value(self, keys=keys)
        epsilonr, mur, sigma = [complex(self.eval_phys_expr(str(value), name)[0])
                                for value, name in zip(expressions, keys)]
        if not (np.isfinite(omega) and omega > 0 and np.all(np.isfinite([epsilonr, mur, sigma]))):
            raise ValueError('Port analysis requires a positive frequency and finite material values.')
        return geometry, PortParameters(omega=omega, epsilonr=epsilonr, mur=mur, sigma=sigma)

    def _forward_power_text(self, candidate, expression):
        if candidate.forward_fraction is None:
            return '--'
        try:
            power = abs(complex(self.eval_phys_expr(str(expression), 'incident power')[0]))
        except (ArithmeticError, ValueError, NameError, TypeError, SyntaxError):
            return '--'
        return f'{power*candidate.forward_fraction:.6g}' if np.isfinite(power) else '--'

    @staticmethod
    def _mode_restriction(choice, harmonic, mode):
        if mode.family == 'TEM':
            if choice != 'Coax(MM)' or harmonic != 0:
                return 'TEM requires a coaxial aperture at m=0.'
        elif mode.n < 1:
            return 'Retain TE or TM modes of positive order.'
        elif mode.m != harmonic:
            return f'The aperture uses m={harmonic}.'
        return None

    def on_select_modes(self, choice, event):
        import wx
        from ifigure.utils.edit_list import SelectableELP
        from petram.phys.common.rf_port_gui import PortModeDialog
        from petram.phys.common.rf_portmodes.mode_catalog import (
            PortModeCandidate, analyze_mode_candidates, enumerate_mode_candidates, parse_mode_label,
        )

        button = event.GetEventObject()
        parent = button.GetTopLevelParent()
        engine = getattr(parent.GetParent(), 'engine', None)
        settings = self._mode_settings_for(choice)
        try:
            harmonic = self._mode()
        except (ArithmeticError, ValueError, NameError, TypeError, SyntaxError) as error:
            wx.MessageBox(str(error), 'Select port modes', wx.OK | wx.ICON_ERROR, parent=parent)
            return

        def restriction(candidate):
            try:
                mode = parse_mode_label(candidate.label)
            except ValueError as error:
                return str(error)
            return self._mode_restriction(choice, harmonic, mode)

        mesh = None if engine is None else engine.get_mesh(mm=self)
        provider = None
        diagnostic = None
        modes = []
        geometry = None
        if mesh is None or hasattr(mesh, 'GetComm'):
            diagnostic = 'Load a serial viewer mesh to calculate port mode candidates.'
        else:
            try:
                geometry, parameters = self._analyze_aperture(engine, mesh, choice, harmonic)

                def candidates(count):
                    selectable = enumerate_mode_candidates(geometry, parameters, count,
                                                           harmonic=harmonic)
                    display_count = len(selectable) if count is None else count
                    visible = enumerate_mode_candidates(geometry, parameters, display_count)
                    known = {candidate.label for candidate in visible}
                    visible.extend(candidate for candidate in selectable if candidate.label not in known)
                    return visible

                modes = candidates(settings['candidate_count'])
            except (ArithmeticError, ValueError, NameError, TypeError, SyntaxError) as error:
                diagnostic = str(error)
                geometry = None
            else:
                provider = candidates

        known = {mode.label for mode in modes}
        retained = settings['retained'].split()
        if choice == 'Coax(MM)' and 'TEM' not in known:
            modes.append(PortModeCandidate('TEM'))
            known.add('TEM')
        for label in retained:
            if label in known:
                continue
            candidate = PortModeCandidate(label)
            if geometry is not None:
                try:
                    candidate, = analyze_mode_candidates(geometry, parameters, [label])
                except (ArithmeticError, ValueError):
                    pass
            modes.append(candidate)

        dialog = PortModeDialog(parent, modes, settings, title=f'{choice} mode settings (m={harmonic})',
                                candidate_provider=provider, mode_restriction=restriction,
                                diagnostic=diagnostic, forward_power=self._forward_power_text)
        if choice == 'Parallel-plate(MM)':
            dialog.grid.SetToolTip('Radial wavelength and decay length are asymptotic values. '
                                   'Real forward power is evaluated at the aperture radius.')
        try:
            if dialog.ShowModal() == wx.ID_OK:
                accepted = dialog.GetValue()
                kept = [label for label in retained if label in accepted['excitation']]
                accepted['retained'] = ' '.join(dict.fromkeys(kept + accepted['retained'].split()))
                self.mode_settings[choice] = accepted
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
        try:
            if self.modemn is None:
                self._sinusoidal_order()
            else:
                self._retained_labels()
        except ValueError as error:
            return False, 'Invalid retained modes', str(error)
        if not self.isTimeDependent_RHS:
            return False, 'Varying RHS is not set', 'Set it in the Time/NL Dep. panel for port scans.'
        return True, '', ''

    def _sinusoidal_order(self):
        if self.mode != 'TE':
            raise ValueError('Sinusoidal ports require the TE mode family.')
        order = self.mn[0]
        if int(order) != order or order < 1:
            raise ValueError('Sinusoidal TE requires a positive integer plate order.')
        return int(order)

    def _retained_labels(self):
        if self.modemn is None:
            return (f'TE({self._mode()},{self._sinusoidal_order()})',)
        labels = tuple(self._mode_settings_for(self.modemn)['retained'].split())
        if not labels or len(set(labels)) != len(labels):
            raise ValueError('Select at least one retained mode and retain each mode only once.')
        return labels

    def _field_spaces(self):
        if self.modemn == 'Coax(MM)' and self._retained_labels() == ('TEM',):
            return (0,)
        return (0, 1)

    def _is_radial(self):
        return self.modemn in (None, 'Parallel-plate(MM)')

    def preprocess_params(self, engine):
        from petram.phys.common.rf_portmode import (
            analytical_port_coefficients_2da, generate_portprofile_2da,
        )
        from petram.phys.common.rf_portmodes.mode_catalog import parse_mode_label

        harmonic = self._mode()
        modes = [parse_mode_label(label) for label in self._retained_labels()]
        for mode in modes:
            error = self._mode_restriction(self.modemn, harmonic, mode)
            if error:
                raise ValueError(error)
        mesh = engine.get_emesh(mm=self)
        geometry, parameters = self._analyze_aperture(
            engine, mesh, self.modemn, harmonic, selection=set(self._sel_index))
        cnorm = self.get_root_phys().get_coeff_norm()
        profiles = [generate_portprofile_2da(geometry, mode, parameters) for mode in modes]
        self._propagating_modes = tuple(
            parameters.omega**2*profile.epsilon.real*profile.mu.real > profile.kc**2
            for profile in profiles)
        self._outgoing_coefficients = [
            analytical_port_coefficients_2da(profile, cnorm) for profile in profiles]
        self._projection_tests = [self._electric_projection_tests(profile) for profile in profiles]
        self._incoming_coefficients = None
        if self._is_radial():
            incident_profiles = [generate_portprofile_2da(geometry, mode, parameters, incoming=True)
                                 for mode in modes]
            self._incoming_coefficients = [
                analytical_port_coefficients_2da(profile, cnorm) for profile in incident_profiles]
            if self.modemn is None:
                # Saved amplitudes multiply the original -(n/b)*sin(n*pi*z/b)
                # electric shape. Match that electric field at its first antinode.
                order = modes[0].n
                z = geometry.ctr[2] - geometry.b/2 + geometry.b/(2*order)
                point = np.array([geometry.a, z])
                e_phi = incident_profiles[0].electric[1](point)/geometry.a
                self._saved_amplitude_scale = -(order/geometry.b)/e_phi
        self._projection_rows = None
        self._incident_projection = None

    def _electric_projection_tests(self, profile):
        """
        Weight the electric trace for the meridional and scaled azimuthal spaces.
        """
        electric_rz, electric_q = profile.electric

        @mfem.jit.vector(sdim=2, shape=(2,), complex=True)
        def vector_test(x):
            return x[0]*electric_rz(x)

        if self._field_spaces() == (0,):
            return (vector_test,)

        @mfem.jit.scalar(sdim=2, complex=True)
        def scalar_test(x):
            return electric_q(x)/x[0] if x[0] != 0. else 0j

        return vector_test, scalar_test

    def _incident_amplitude(self, label):
        if self.modemn is None:
            power = self.eval_phys_expr(self.inc_amp_txt, 'incident drive')[0]
            phase = self.eval_phys_expr(self.inc_phase_txt, 'incident phase', chk_float=True)[0]
            if not self.sinusoidal_power_input:
                return self._saved_amplitude_scale*power*np.exp(1j*np.deg2rad(phase))
        else:
            excitation = self._mode_settings_for(self.modemn)['excitation'][label]
            power = self.eval_phys_expr(excitation['power'], 'incident power')[0]
            phase = self.eval_phys_expr(excitation['phase'], 'incident phase', chk_float=True)[0]
        return incident_amplitude_from_power(power, phase)

    def set_scan_excitation(self, power, phase=None, *, mode_index=0):
        """
        Drive one retained mode in power units and clear the other incident drives.
        """
        if self.modemn is None:
            self.sinusoidal_power_input = True
            self.inc_amp_txt = str(power)
            if phase is not None:
                self.inc_phase_txt = str(phase)
            return

        selected = self._retained_labels()[mode_index]
        settings = self._mode_settings_for(self.modemn)
        excitation = {
            label: {**drive, 'power': str(power if label == selected else 0.)}
            for label, drive in settings['excitation'].items()
        }
        if phase is not None:
            excitation[selected]['phase'] = str(phase)
        self.mode_settings[self.modemn] = {**settings, 'excitation': excitation}

    @staticmethod
    def _boundary_integrator(kfes):
        return mfem.VectorFEDomainLFIntegrator if kfes == 0 else mfem.BoundaryLFIntegrator

    @staticmethod
    def _project_trace(engine, fes, restriction, coefficient, kfes):
        parts = []
        for part in ('real', 'imag'):
            trace = engine.new_gf(fes)
            trace.Assign(0.)
            value = getattr(coefficient, part)
            if kfes == 0:
                trace.ProjectBdrCoefficientTangent(value, restriction)
            else:
                trace.ProjectBdrCoefficient(value, restriction)
            parts.append(engine.x2X(trace).GetDataArray().copy())
        return parts[0] + 1j*parts[1]

    def _assemble_projection(self, engine):
        """
        Normalize the two electric trace blocks with one joint Gram matrix.
        """
        restriction = self.get_restriction_array(engine)
        row_blocks = []
        count = len(self._outgoing_coefficients)
        gram = np.zeros((count, count), dtype=complex)
        incident = np.zeros_like(gram) if self._is_radial() else None
        for kfes in self._field_spaces():
            fes = engine.get_fes(self.get_root_phys(), kfes)
            integrator = self._boundary_integrator(kfes)
            rows, traces = [], []
            for (electric, _), tests in zip(self._outgoing_coefficients, self._projection_tests):
                row_parts = []
                for part in ('real', 'imag'):
                    test = self.restrict_coeff(getattr(tests[kfes], part), engine, vec=kfes == 0)
                    lf = engine.new_lf(fes)
                    lf.AddBoundaryIntegrator(integrator(test))
                    lf.Assemble()
                    row_parts.append(engine.b2B(lf).GetDataArray().copy())

                rows.append(row_parts[0] - 1j*row_parts[1])
                traces.append(self._project_trace(engine, fes, restriction, electric[kfes], kfes))

            rows = np.asarray(rows)
            gram += rows @ np.asarray(traces).T
            row_blocks.append(rows)
            if incident is not None:
                incoming_traces = [self._project_trace(engine, fes, restriction, electric[kfes], kfes)
                                   for electric, _ in self._incoming_coefficients]
                incident += rows @ np.asarray(incoming_traces).T

        if use_parallel:
            comm = engine.get_emesh(mm=self).GetComm()
            gram = comm.allreduce(gram)
            if incident is not None:
                incident = comm.allreduce(incident)
        try:
            projection = np.linalg.solve(gram, np.concatenate(row_blocks, axis=1))
            if incident is not None:
                self._incident_projection = np.linalg.solve(gram, incident)
        except np.linalg.LinAlgError as error:
            raise ValueError(f'{self.name()}: retained port traces are linearly dependent on this mesh.') from error
        offsets = np.cumsum([block.shape[1] for block in row_blocks[:-1]])
        return np.split(projection, offsets, axis=1)

    def has_lf_contribution(self, kfes):
        return kfes in self._field_spaces() and any(
            self._incident_amplitude(label) != 0. for label in self._retained_labels())

    def add_lf_contribution(self, engine, b, real=True, kfes=0):
        if real:
            dprint1("Add LF contribution(real)" + str(self._sel_index))
        else:
            dprint1("Add LF contribution(imag)" + str(self._sel_index))

        integrator = self._boundary_integrator(kfes)
        add_coefficients = mfem.VectorSumCoefficient if kfes == 0 else mfem.SumCoefficient
        coefficients = self._outgoing_coefficients
        sign = 1.
        if self._incoming_coefficients is not None:
            coefficients = self._incoming_coefficients
            sign = -1.
        for label, (_, magnetic) in zip(self._retained_labels(), coefficients):
            amplitude = sign*self._incident_amplitude(label)
            if amplitude == 0.:
                continue
            alpha, beta = ((amplitude.real, -amplitude.imag) if real
                           else (amplitude.imag, amplitude.real))
            field = magnetic[kfes]
            coefficient = add_coefficients(field.real, field.imag, alpha, beta)
            self.add_integrator(engine, 'inc_amp', coefficient, b.AddBoundaryIntegrator, integrator)

    def has_extra_DoF(self, kfes):
        return kfes in self._field_spaces()

    def get_extra_NDoF(self):
        return 1

    def extra_has_crosscoupling(self):
        return self.modemn is not None

    def extra_names_len(self):
        return len(self._retained_labels()) if self.extra_has_crosscoupling() else 1

    def extra_DoF_name2(self, kfes=0):
        fields = self.get_root_phys().dep_vars
        if self.modemn is None:
            return f'{fields[1]}_port{self.port_idx}'
        label = self._retained_labels()[kfes]
        suffix = label.replace('(', '_').replace(',', '_').replace(')', '').replace('-', 'm')
        return f'{fields[0]}_port_{self.port_idx}_{suffix}'

    def get_probes(self):
        return [self.extra_DoF_name2(index) for index in range(self.extra_names_len())]

    def postprocess_extra(self, sol, flag, sol_extra):
        name = self.name() + '_' + str(self.port_idx)
        sol_extra[name] = sol.toarray()

    def add_extra_contribution(self, engine, **kwargs):
        """
        Assemble one field block of the named outgoing-mode equation.
        """
        dprint1("Add Extra contribution" + str(self._sel_index))

        from mfem.common.chypre import Array2PyVec, IdentityPyMat, LF2PyVec, PyVec2PyMat

        kfes = kwargs['kfes']
        index = self.get_probes().index(kwargs['extra_name'])
        if self._projection_rows is None:
            self._projection_rows = self._assemble_projection(engine)
        row = -self._projection_rows[kfes][index]
        if use_parallel:
            from mfem.common.chypre import CHypreVec
            projection = CHypreVec(row.real.copy(), row.imag.copy())
        else:
            projection = row.reshape(-1, 1)
        projection = PyVec2PyMat(projection).transpose()

        fes = engine.get_fes(self.get_root_phys(), kfes)
        integrator = self._boundary_integrator(kfes)
        _, magnetic = self._outgoing_coefficients[index]
        forms = []
        for part in ('real', 'imag'):
            coefficient = self.restrict_coeff(getattr(magnetic[kfes], part), engine, vec=kfes == 0)
            lf = engine.new_lf(fes)
            lf.AddBoundaryIntegrator(integrator(coefficient))
            lf.Assemble()
            forms.append(lf)
        column = PyVec2PyMat(LF2PyVec(*forms))

        # Place the shared outgoing diagonal and incident projection RHS once.
        if kfes == 0:
            labels = self._retained_labels()
            if self._incident_projection is None:
                incident = self._incident_amplitude(labels[index])
            else:
                amplitudes = np.array([self._incident_amplitude(label) for label in labels])
                incident = self._incident_projection[index] @ amplitudes
            rhs = Array2PyVec(np.array([-incident]))
            return column, projection, IdentityPyMat(1), rhs, True
        return column, projection, None, None, False
