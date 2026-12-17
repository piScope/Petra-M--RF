"""
Check saved EM1D examples and explicit complex-medium port variations.

The evanescent baseline preserves the saved physical inputs and refines its
mesh. References use evaluated model inputs, independently of port helpers.
"""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys

import numpy as np
import pytest


REPOSITORY = Path(__file__).resolve().parents[2]
# Expected outgoing beta sign relative to the principal complex square root.
CASES = {
    'saved_evanescent': None,
    'conductive': (2.+.1j, 1., .02, .2, .3, 1),
    'permeability_loss': (1., 1.+.3j, 0., .2, .3, 1),
    'negative_epsilon': (-1., 1., 0., .2, .3, 1),
    'transverse_cutoff': (1., 1., 0., 1.2, .3, 1),
    'negative_index': (-2., -1., 0., .2, .3, -1),
    'lossy_negative_index': (-2.+.1j, -1.+.1j, 0., .2, .3, -1),
}


def solve_worker(case, driven_end, refinement):
    """
    Solve a uniform medium with a prescribed incident tangential electric field.
    """
    import petram.mfem_config as config
    config.use_parallel = False
    os.environ['PETRAM_ARRAY_ID'] = '0'
    os.environ['PETRAM_ARRAY_COUNT'] = '1'
    import mfem.ser as mfem
    import petram.debug as debug
    from petram.engine import SerialEngine
    from petram.mesh.mesh_model import Mesh1D
    from petram.phys.phys_const import epsilon0, mu0

    debug.set_debug_level(0)
    model = runpy.run_path('model.py', run_name='port_regression')['make_model']()
    model.root_path = os.getcwd()
    model.model_path = os.getcwd()
    phys = model['Phys']['EM1D1']
    material = phys['Domain']['Vac1']
    ports = [phys['Boundary']['Port1'], phys['Boundary']['Port2']]
    if case == 'saved_evanescent':
        # The left-driven baseline keeps the saved physical setup unchanged.
        # Its right-driven counterpart exchanges only the incident expressions.
        if driven_end == 1:
            for name in ('inc_amp_y_txt', 'inc_amp_z_txt', 'inc_phase_txt'):
                left, right = getattr(ports[0], name), getattr(ports[1], name)
                setattr(ports[0], name, right)
                setattr(ports[1], name, left)
        sign = 1
    else:
        eps, mur, sigma, ny, nz, sign = CASES[case]
        omega = 2*np.pi*1e9
        ky, kz = np.array([ny, nz])*omega*np.sqrt(epsilon0*mu0)
        mesh_settings = model['Mesh']['MFEMMesh1']['Mesh1D']
        mesh_settings.length_txt = '.12'
        mesh_settings.nsegs_txt = '12'
        phys.freq_txt = '1e9'
        # Explicit variations retain the original complex-material coverage.
        amp = np.array([.8+.3j, -.4+.2j])*np.exp(1j*np.deg2rad(27.))
        for node in [material, *ports]:
            node.epsilonr_txt = repr(eps)
            node.mur_txt = repr(mur)
            node.sigma_txt = repr(sigma)
            node.ky_txt = repr(float(ky))
            node.kz_txt = repr(float(kz))
        for end, port in enumerate(ports):
            port.inc_amp_y_txt = repr(complex(amp[0])) if end == driven_end else '0.'
            port.inc_amp_z_txt = repr(complex(amp[1])) if end == driven_end else '0.'
            port.inc_phase_txt = '0.'

    engine = SerialEngine(model=model)
    solvers = engine.run_build_ns(dir=os.getcwd())
    for node in model['Mesh'].walk():
        if isinstance(node, Mesh1D) and node.is_enabled():
            assert node.eval_strings()
            node.nsegs_txt = ','.join(str(n*refinement) for n in node.nsegs)
    for index, solver in enumerate(solvers):
        solver.run(engine, is_first=index == 0)

    # Read physical inputs from the evaluated example rather than assuming
    # the constants used to construct one of the optional variations.
    eps, mur, sigma, ky, kz = material.vt.make_value_or_expression(material)
    _, omega = phys.get_freq_omega()
    beta = sign*np.sqrt(complex(omega**2*mu0*mur*
                               (epsilon0*eps+1j*sigma/omega)-ky**2-kz**2))
    if case == 'saved_evanescent':
        assert beta.real == 0 and beta.imag > 0
    for port in ports:
        _, _, port_eps, port_mu, port_sigma, port_ky, port_kz = port.vt.make_value_or_expression(port)
        np.testing.assert_allclose([port_eps, port_mu, port_sigma, port_ky, port_kz],
                                   [eps, mur, sigma, ky, kz])
    incident, phase, *_ = ports[driven_end].vt.make_value_or_expression(ports[driven_end])
    amp = np.asarray(incident)*np.exp(1j*np.deg2rad(phase))
    other_incident, *_ = ports[1-driven_end].vt.make_value_or_expression(ports[1-driven_end])
    np.testing.assert_array_equal(other_incident, [0., 0.])

    _, solutions, _, _, _, _, names = engine.assembled_blocks
    fields = []
    for j, name in enumerate(phys.dep_vars[:3]):
        fes = engine.get_fes(phys, j)
        values = solutions[0][names.index(name), 0].toarray().ravel()
        real, imag = mfem.GridFunction(fes), mfem.GridFunction(fes)
        real.GetDataArray()[:] = values.real
        imag.GetDataArray()[:] = values.imag
        fields.append((real, imag))
    mesh = fields[0][0].FESpace().GetMesh()
    nodes, gauss_weights = np.polynomial.legendre.leggauss(6)
    x, weights, electric = [], [], []
    for element in range(mesh.GetNE()):
        transform = mesh.GetElementTransformation(element)
        for coordinate, weight in zip((nodes+1)/2, gauss_weights/2):
            point = mfem.IntegrationPoint()
            point.Set1(float(coordinate))
            transform.SetIntPoint(point)
            x.append(transform.Transform(point)[0])
            weights.append(weight*transform.Weight())
            electric.append([real.GetValue(element, point)+1j*imag.GetValue(element, point)
                             for real, imag in fields])
    x, weights, electric = np.array(x), np.array(weights), np.array(electric)
    left = mesh.GetVertexArray(0)[0]
    right = mesh.GetVertexArray(mesh.GetNV()-1)[0]
    length = right-left
    direction = 1 if driven_end == 0 else -1
    distance = x-left if driven_end == 0 else right-x
    forward = np.exp(1j*beta*distance)
    polarization = np.r_[-(ky*amp[0]+kz*amp[1])/(direction*beta), amp]
    ideal = forward[:, None]*polarization
    error = np.sqrt(np.sum(weights[:, None]*abs(electric-ideal)**2)/
                    np.sum(weights[:, None]*abs(ideal)**2))
    # Fit outgoing and unwanted returning waves, including the longitudinal E.
    # Reference each wave at its own source end, so neither basis column
    # grows exponentially across a strongly evanescent example.
    returning = np.exp(1j*beta*(length-distance))
    basis = np.column_stack((forward, returning))
    fitted = np.linalg.lstsq(basis*np.sqrt(weights[:, None]),
                             electric*np.sqrt(weights[:, None]), rcond=None)[0]
    amplitude_error = np.linalg.norm(fitted-np.vstack((polarization, np.zeros(3))))/np.linalg.norm(polarization)
    outgoing = []
    for port in ports:
        outgoing.append([complex(solutions[0][names.index(port.extra_DoF_name2(j)), 0].toarray().item())
                         for j in range(2)])
    expected_outgoing = np.zeros((2, 2), dtype=complex)
    expected_outgoing[1-driven_end] = amp*np.exp(1j*beta*length)
    port_error = np.linalg.norm(np.array(outgoing)-expected_outgoing)/np.linalg.norm(amp)
    metrics = dict(elements=mesh.GetNE(), relative_l2_error=float(error),
                   relative_amplitude_error=float(amplitude_error),
                   relative_port_error=float(port_error))
    Path('metrics.json').write_text(json.dumps(metrics, indent=2))
    np.savez('samples.npz', x=x, weights=weights, E=electric, ideal=ideal)
    print('METRICS', metrics, flush=True)


@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('driven_end', [0, 1], ids=['left', 'right'])
def test_complex_port_termination(case, driven_end, tmp_path):
    """
    Check fields, unwanted reflection, port amplitudes, and mesh convergence.
    """
    errors = []
    for refinement in (1, 2):
        work = tmp_path/f'x{refinement}'
        example = 'em1d_evanecent' if case == 'saved_evanescent' else 'em1d_planewave'
        shutil.copytree(REPOSITORY/'examples'/example, work)
        environment = os.environ.copy()
        paths = [str(REPOSITORY/'python')]
        paths.extend(str(Path(p).resolve()) for p in
                     environment.get('PYTHONPATH', '').split(os.pathsep) if p)
        environment['PYTHONPATH'] = os.pathsep.join(paths)
        log = work/'run.log'
        with log.open('w') as stream:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), '--worker',
                 case, str(driven_end), str(refinement)], cwd=work, env=environment,
                stdout=stream, stderr=subprocess.STDOUT, timeout=180)
        assert result.returncode == 0, f'Solve failed; see {log}\n{log.read_text()[-6000:]}'
        metrics = json.loads((work/'metrics.json').read_text())
        # The saved example resolves a much shorter decay length relative
        # to its domain than the material variations. Keep its saved mesh
        # and require both an absolute bound and cubic convergence.
        field_tolerance = 2e-4 if case == 'saved_evanescent' else 2e-5
        assert metrics['relative_l2_error'] < field_tolerance/refinement**3, metrics
        assert metrics['relative_amplitude_error'] < 2e-5/refinement**3, metrics
        assert metrics['relative_port_error'] < 2e-5/refinement**3, metrics
        errors.append(metrics['relative_l2_error'])
    assert errors[1] < errors[0]/4, errors


if __name__ == '__main__' and sys.argv[1:2] == ['--worker']:
    solve_worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
