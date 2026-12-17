"""
Check EM1D port blocks against the plane-wave boundary admittance.
"""
from types import SimpleNamespace
import pickle
import unittest

import mfem.ser as mfem
import numpy as np

from petram.phys.em1d.em1d_port import EM1D_Port, E_port, jwH_port, outgoing_beta
from petram.phys.phys_const import epsilon0, mu0


class PortCouplingTest(unittest.TestCase):
    def test_native_polarization_blocks(self):
        cases = (
            (1., 1., 0., .1, .3, 1),
            (1., 1., 0., 1.2, .3, 1),
            (-1., 1., 0., .1, .3, 1),
            (2.+.2j, 1., .02, .1, .3, 1),
            (1., 1.+.3j, 0., .1, .3, 1),
            (-2., -1., 0., .1, .3, -1),
            (-2.+.1j, -1.+.1j, 0., .1, .3, -1),
        )
        for eps, mur, sigma, ny, nz, sign in cases:
            with self.subTest(eps=eps, mur=mur, sigma=sigma, ny=ny):
                self.check_native_polarization_blocks(eps, mur, sigma, ny, nz, sign)

    def check_native_polarization_blocks(self, eps, mur, sigma, ny, nz, sign):
        mesh = mfem.Mesh.MakeCartesian1D(2, .9)
        fec = mfem.H1_FECollection(2, 1)
        fes = mfem.FiniteElementSpace(mesh, fec)
        omega = 2*np.pi*1e9
        cnorm = 1.7
        k0 = omega*np.sqrt(epsilon0*mu0)
        ky, kz = ny*k0, nz*k0
        beta = sign*np.sqrt(complex(omega**2*mu0*mur*
                                       (epsilon0*eps+1j*sigma/omega)-ky*ky-kz*kz))
        kt = np.array([ky, kz])
        admittance = -1j*cnorm/(mu0*mur)*(beta*np.eye(2)+np.outer(kt, kt)/beta)
        amp = np.array([1+.2j, -.3+.4j])
        phase = 23.
        root = SimpleNamespace(
            dep_vars=['Ex', 'Ey', 'Ez', 'psi'], emesh_idx=0,
            get_freq_omega=lambda: (omega/(2*np.pi), omega),
            get_coeff_norm=lambda: cnorm, get_metric=lambda: None)
        engine = SimpleNamespace(
            emeshes=[mesh], max_bdrattr=2,
            get_fes=lambda phys, kfes: fes,
            new_lf=mfem.LinearForm, new_gf=mfem.GridFunction,
            x2X=lambda x: x, b2B=lambda b: b)
        port = EM1D_Port()
        port.get_root_phys = lambda: root
        port.vt = SimpleNamespace(
            preprocess_params=lambda obj: None,
            make_value_or_expression=lambda obj: (amp, phase, eps, mur, sigma, ky, kz))
        self.assertEqual([port.extra_DoF_name2(i) for i in range(2)],
                         ['Ey_port1', 'Ez_port1'])
        self.assertEqual([port.has_extra_DoF(i) for i in range(4)],
                         [False, True, True, False])

        for boundary, normal in ((1, -1.), (2, 1.)):
            port._sel_index = [boundary]
            port.norm = normal
            endpoint = np.zeros(fes.GetVSize())
            # Project the selected endpoint to avoid assuming DOF ordering.
            trace = mfem.GridFunction(fes)
            trace.Assign(0.)
            marker = mfem.intArray([int(boundary == i) for i in (1, 2)])
            trace.ProjectBdrCoefficient(mfem.ConstantCoefficient(1.), marker)
            endpoint[:] = trace.GetDataArray()
            for target in (1, 2):
                source_r = mfem.LinearForm(fes)
                source_i = mfem.LinearForm(fes)
                port.add_lf_contribution(engine, source_r, real=True, kfes=target)
                port.add_lf_contribution(engine, source_i, real=False, kfes=target)
                source_r.Assemble()
                source_i.Assemble()
                source = source_r.GetDataArray() + 1j*source_i.GetDataArray()
                expected = endpoint*(admittance @ amp)[target-1]*np.exp(1j*np.deg2rad(phase))
                np.testing.assert_allclose(source, expected, rtol=1e-12, atol=1e-8)
            for target in (1, 2):
                for polarization in (0, 1):
                    with self.subTest(boundary=boundary, target=target,
                                      polarization=polarization):
                        blocks = port.add_extra_contribution(
                            engine, kfes=target,
                            extra_name=port.extra_DoF_name2(polarization))
                        t1, t2, t3, t4, save = blocks
                        expected = endpoint*admittance[target-1, polarization]
                        np.testing.assert_allclose(
                            t1.toarray().ravel(), expected, rtol=1e-12, atol=1e-8)
                        if target != polarization+1:
                            self.assertIsNone(t2)
                            self.assertIsNone(t3)
                            self.assertIsNone(t4)
                            self.assertFalse(save)
                        else:
                            np.testing.assert_allclose(t2.toarray().ravel(), endpoint)
                            np.testing.assert_allclose(t3.toarray(), [[-1.]])
                            np.testing.assert_allclose(
                                t4.ravel(),
                                [amp[polarization]*np.exp(1j*phase*np.pi/180)])
                            self.assertTrue(save)

    def test_physical_outgoing_branch(self):
        omega = 2*np.pi*1e9
        k0 = omega*np.sqrt(epsilon0*mu0)
        for eps, mur, sigma in ((1., 1., .02), (-1., 1., 0.),
                                (1., 1.+.3j, 0.),
                                (-2.+.1j, -1.+.1j, 0.), (-2., -1., 0.)):
            beta = outgoing_beta(omega, eps, mur, sigma, .2*k0, .3*k0)
            # The same outward coordinate applies at either endpoint.
            self.assertGreaterEqual(beta.imag, 0.)
            self.assertLessEqual(abs(np.exp(1j*beta*.1)), 1.)
            epsilon = epsilon0*eps+1j*sigma/omega
            # Outward flux for independent TE and TM modal electric traces.
            self.assertGreaterEqual((beta/(omega*mu0*mur)).real, 0.)
            self.assertGreaterEqual((omega*epsilon/beta).real, 0.)

    def test_exact_cutoff_diagnostic(self):
        with self.assertRaisesRegex(ValueError, 'exact cutoff'):
            outgoing_beta(1., 0., 1., 0., 0., 0.)

    def test_conductivity_equivalent_permittivity(self):
        omega = 2*np.pi*1e9
        root = SimpleNamespace(get_freq_omega=lambda: (1e9, omega),
                               get_coeff_norm=lambda: 1.7)
        bdry = SimpleNamespace(get_root_phys=lambda: root, norm=1.)
        sigma = .02+.003j
        eps = 2.+.2j
        equivalent_eps = eps+1j*sigma/(omega*epsilon0)
        for normal in (-1., 1.):
            bdry.norm = normal
            for coefficient in (E_port, jwH_port):
                for direction in ('y', 'z'):
                    for real in (False, True):
                        kwargs = dict(real=real, amp=(.8+.3j, -.4+.2j),
                                      mur=1.+.1j, ky=2., kz=3., direction=direction)
                        conductive = coefficient(bdry, eps=eps, sigma=sigma, **kwargs)
                        dielectric = coefficient(bdry, eps=equivalent_eps, **kwargs)
                        np.testing.assert_allclose(conductive.EvalValue([0.]),
                                                   dielectric.EvalValue([0.]),
                                                   rtol=1e-13, atol=1e-8)

    def test_old_model_acquires_zero_conductivity(self):
        port = EM1D_Port()
        for name in port.vt['sigma'].add_attribute({}):
            delattr(port, name)
        restored = pickle.loads(pickle.dumps(port))
        self.assertEqual(complex(restored.sigma_txt), 0.)

    def test_incident_source_keeps_cross_response(self):
        port = EM1D_Port()
        # A zero incident Ez does not imply zero Hy boundary forcing.
        port.inc_amp_y_txt = '1.0'
        port.inc_amp_z_txt = '0.0'
        self.assertEqual([port.has_lf_contribution(i) for i in range(4)],
                         [False, True, True, False])


if __name__ == '__main__':
    unittest.main()
