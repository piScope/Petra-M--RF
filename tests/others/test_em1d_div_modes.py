"""
Native EM1D constraint blocks checked against independent weak integration.
"""

from types import SimpleNamespace
import unittest

import mfem.ser as mfem
import numpy as np

from petram.phys.em1d.em1d_anisotropic import EM1D_Anisotropic
from petram.phys.em1d.em1d_div import EM1D_Div
from petram.phys.em1d.em1d_vac import EM1D_Vac
from petram.phys.phys_const import epsilon0


class DivModeTest(unittest.TestCase):
    def test_native_mixed_blocks(self):
        mesh = mfem.Mesh.MakeCartesian1D(1, 1.)
        h1_fec = mfem.H1_FECollection(1, 1)
        l2_fec = mfem.L2_FECollection(0, 1)
        h1 = mfem.FiniteElementSpace(mesh, h1_fec)
        l2 = mfem.FiniteElementSpace(mesh, l2_fec)
        omega, norm = 3.2e7, 2.5
        ky, kz = 2., -3.
        root = SimpleNamespace(
            ind_vars='x', emesh_idx=0, get_metric=lambda: None,
            get_freq_omega=lambda: (omega/(2*np.pi), omega),
            get_coeff_norm=lambda: norm)
        epsilon = np.array([[2+.4j, 3-2j, -1+.5j],
                            [4-3j, 5+2j, 2+4j],
                            [-2+1j, 1-2j, 6-1j]])
        sigma = np.array([[.003-.001j, .002+.004j, -.003j],
                          [.005, .006-.002j, .001j],
                          [-.004, .003+.002j, .008]])
        cases = (
            (EM1D_Vac, '2+x+0.4j', '0.003+x*0.001-0.001j',
             lambda x: np.eye(3)*(2+x+.4j),
             lambda x: np.eye(3)*(.003+x*.001-.001j)),
            (EM1D_Anisotropic, 'epsilon+eye(3)*x',
             'sigma+eye(3)*x*0.001',
             lambda x: epsilon+np.eye(3)*x,
             lambda x: sigma+np.eye(3)*x*.001))
        points, weights = np.polynomial.legendre.leggauss(3)

        div = EM1D_Div()
        div.get_root_phys = lambda: root
        div._sel_index = [1]
        for material_cls, e, s, eref, sref in cases:
            dom = material_cls()
            dom.get_root_phys = lambda: root
            values = (e, 1.3+.1j, s, ky, kz)
            dom.vt = SimpleNamespace(make_value_or_expression=lambda obj: values)
            dom._local_ns = {}
            dom._global_ns = {'np': np, 'epsilon': epsilon, 'sigma': sigma,
                              'eye': np.eye}
            dom.compile_coeffs()
            engine = SimpleNamespace(
                emeshes=[mesh], max_attr=1,
                find_domain_by_index=lambda *args, **kwargs: dom)

            for ex_h1 in (False, True):
                for mode in (0, 1):
                    div.material_weighting = mode
                    for j in range(3):
                        trial = h1 if ex_h1 or j > 0 else l2
                        expected = np.zeros((2, trial.GetVSize()), dtype=complex)
                        for point, weight in zip(points, weights):
                            x = (point+1)/2
                            shape = np.array([1-x, x])
                            trial_shape = shape if trial is h1 else np.ones(1)
                            q = (norm*(-epsilon0*omega**2*eref(x)
                                       - 1j*omega*sref(x)) if mode == 0
                                 else np.eye(3))
                            expected += weight/2*(
                                -np.outer([-1., 1.], trial_shape)*q[0, j]
                                + np.outer(shape, trial_shape)
                                * 1j*(ky*q[1, j]+kz*q[2, j]))

                        for transpose in (False, True):
                            for conjugate in (False, True):
                                for real in (False, True):
                                    with self.subTest(
                                            material=material_cls.__name__,
                                            ex_h1=ex_h1, mode=mode, component=j,
                                            transpose=transpose,
                                            conjugate=conjugate, real=real):
                                        form = mfem.MixedBilinearForm(
                                            h1 if transpose else trial,
                                            trial if transpose else h1)
                                        div.add_mix_contribution2(
                                            engine, form, 3, j, transpose,
                                            conjugate, real=real)
                                        form.Assemble()
                                        form.Finalize()
                                        actual = form.SpMat().ToDenseMatrix().GetDataArray().copy()
                                        ref = expected.conj() if conjugate else expected
                                        ref = ref.T if transpose else ref
                                        ref = ref.real if real else ref.imag
                                        np.testing.assert_allclose(
                                            actual, ref, rtol=1e-11, atol=1e-8)


if __name__ == '__main__':
    unittest.main()
