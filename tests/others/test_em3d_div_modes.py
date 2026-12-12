"""
Native mixed-form checks against independent integration of -grad(psi) Q E.
"""

from types import SimpleNamespace
import unittest

import mfem.ser as mfem
import numpy as np

from petram.phys.em3d.em3d_anisotropic import EM3D_Anisotropic
from petram.phys.em3d.em3d_div import EM3D_Div, material_weighting_opts
from petram.phys.em3d.em3d_pml import EM3D_LinearPML
from petram.phys.em3d.em3d_vac import EM3D_Vac
from petram.phys.phys_const import epsilon0


class DivModeTest(unittest.TestCase):
    def test_panel_round_trip(self):
        div = EM3D_Div()
        self.assertEqual(div.material_weighting, 0)
        for mode, label in enumerate(material_weighting_opts):
            with self.subTest(mode=mode):
                div.import_panel1_value(('0.0', 'exterior_bdr', label))
                self.assertEqual(div.material_weighting, mode)
                self.assertEqual(div.get_panel1_value(),
                                 ('0.0', 'exterior_bdr', label))
        self.assertEqual(len(div.panel1_param()), len(div.panel1_tip()))

    def test_native_mixed_blocks(self):
        mesh = mfem.Mesh.MakeCartesian3D(
            2, 1, 1, mfem.Element.HEXAHEDRON, 2., 1., 1.)
        mesh.GetElement(1).SetAttribute(2)
        mesh.SetAttributes()
        nd_fec = mfem.ND_FECollection(1, 3)
        h1_fec = mfem.H1_FECollection(1, 3)
        nd = mfem.FiniteElementSpace(mesh, nd_fec)
        h1 = mfem.FiniteElementSpace(mesh, h1_fec)
        rule = mfem.IntRules.Get(mfem.Geometry.CUBE, 8)
        omega, norm = 3.2e7, 2.5
        root = SimpleNamespace(
            ind_vars='x,y,z', emesh_idx=0, get_metric=lambda: None,
            get_freq_omega=lambda: (omega/(2*np.pi), omega),
            get_coeff_norm=lambda: norm)

        class Constraint(EM3D_Div):
            def get_root_phys(self):
                return root

            def add_integrator(self, *args, **kwargs):
                # Use one explicit quadrature rule for the numerical oracle
                # and native assembly, including rational PML coefficients.
                kwargs['ir'] = rule
                return super().add_integrator(*args, **kwargs)

        div = Constraint()
        div._sel_index = [1]
        epsilon = np.array([[2+.4j, 1-2j, -.5j],
                            [3+1j, 4-.2j, 2j],
                            [-1j, .5+2j, 3+.7j]])
        sigma = np.array([[.003-.001j, .002j, -.001],
                          [.005, .006-.002j, .001j],
                          [-.004j, .003, .008]])
        materials = ((EM3D_Vac, 2+.4j, .003-.001j),
                     (EM3D_Anisotropic, epsilon, sigma))

        for material_cls, e, s in materials:
            dom = material_cls()
            dom.get_root_phys = lambda: root
            values = (e, 1.3+.1j, s) if material_cls is EM3D_Vac else (
                e, np.eye(3)*(1.3+.1j), s)
            dom.vt = SimpleNamespace(make_value_or_expression=lambda obj: values)
            dom._global_ns = {}
            dom._local_ns = {}
            engine = SimpleNamespace(
                emeshes=[mesh], max_attr=2,
                find_domain_by_index=lambda *args, **kwargs: dom)
            base_q = (-epsilon0*omega**2*np.asarray(e)-1j*omega*np.asarray(s))*norm
            if base_q.ndim == 0:
                base_q = np.eye(3)*base_q

            for with_pml in (False, True):
                if with_pml:
                    pml = EM3D_LinearPML()
                    pml.stretch = .3+.8j
                    pml.stretch_dir = [True, False, False]
                    pml.ref_point_coord = np.zeros(3)
                    pml.pml_width = np.ones(3)
                    pml.s_order = 1.
                    dom['PML'] = pml

                for mode in (0, 1):
                    div.material_weighting = mode
                    expected = np.zeros((h1.GetVSize(), nd.GetVSize()),
                                        dtype=complex)
                    # Only domain 1 is constrained. Domain 2 must contribute
                    # nothing, despite sharing interface degrees of freedom.
                    elem = 0
                    tr = mesh.GetElementTransformation(elem)
                    grad = mfem.DenseMatrix(h1.GetFE(elem).GetDof(), 3)
                    vshape = mfem.DenseMatrix(nd.GetFE(elem).GetDof(), 3)
                    local = np.zeros((grad.Height(), vshape.Height()),
                                     dtype=complex)
                    for j in range(rule.GetNPoints()):
                        ip = rule.IntPoint(j)
                        tr.SetIntPoint(ip)
                        h1.GetFE(elem).CalcPhysDShape(tr, grad)
                        nd.GetFE(elem).CalcVShape(tr, vshape)
                        q = np.eye(3, dtype=complex) if mode else base_q
                        if with_pml and mode == 0:
                            stretch = 1+(.3+.8j)*tr.Transform(ip)[0]
                            inv_s = np.diag([1/stretch, 1, 1])
                            q = stretch*inv_s @ q @ inv_s
                        local -= (ip.weight*tr.Weight()
                                  * grad.GetDataArray() @ q
                                  @ vshape.GetDataArray().T)
                    for i, row in enumerate(h1.GetElementVDofs(elem)):
                        for j, col in enumerate(nd.GetElementVDofs(elem)):
                            sign = 1 if col >= 0 else -1
                            col = col if col >= 0 else -1-col
                            expected[row, col] += sign*local[i, j]

                    for transpose in (False, True):
                        for conjugate in (False, True):
                            for real in (False, True):
                                with self.subTest(material=material_cls.__name__,
                                                  pml=with_pml, mode=mode,
                                                  transpose=transpose,
                                                  conjugate=conjugate, real=real):
                                    form = mfem.MixedBilinearForm(
                                        h1 if transpose else nd,
                                        nd if transpose else h1)
                                    div.add_mix_contribution2(
                                        engine, form, 1, 0, transpose, conjugate,
                                        real=real)
                                    form.Assemble()
                                    form.Finalize()
                                    actual = form.SpMat().ToDenseMatrix().GetDataArray().copy()
                                    ref = expected.conj() if conjugate else expected
                                    ref = ref.T if transpose else ref
                                    ref = ref.real if real else ref.imag
                                    np.testing.assert_allclose(actual, ref,
                                                               rtol=1e-11, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
