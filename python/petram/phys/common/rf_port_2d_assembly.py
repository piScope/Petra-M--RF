"""
Joint ND and H1 assembly for analytical two-dimensional ports.
"""
import numpy as np

from petram.mfem_config import use_parallel
import petram.debug as debug

if use_parallel:
    import mfem.par as mfem
else:
    import mfem.ser as mfem

dprint1, _, _ = debug.init_dprints('RFPort2D')


class RFPort2DAssembly:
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
        incident = np.zeros_like(gram) if self._incoming_coefficients is not None else None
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
        return True

    def extra_names_len(self):
        return len(self._retained_labels()) if self.extra_has_crosscoupling() else 1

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
