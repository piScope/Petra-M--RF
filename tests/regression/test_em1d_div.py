"""
Compare EM1D divergence constraints with analytical plane-wave solutions.

Run explicitly with ``python -m pytest tests/regression/test_em1d_div.py -v``.
Each case uses a copied example and isolated serial solver processes, at the
saved resolution and twice that resolution. Expected fields are calculated
from raw material and incident-wave inputs, independently of RF assembly and
port field helpers. Logs, metrics, and complex samples remain in pytest's
temporary directories; use ``-s`` to see their location.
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
CASES = [
    ('em1d_planewave', 'off'),
    ('em1d_planewave', 'divJ'),
    ('em1d_planewave', 'divE'),
    ('em1d_dielectric_interface', 'off'),
    ('em1d_dielectric_interface', 'divJ'),
    ('em1d_magnetic_interface', 'off'),
    ('em1d_magnetic_interface', 'divJ'),
    ('em1d_magnetic_interface', 'divE'),
]


def l2_norm(values, weights):
    """
    Integrate the squared complex-vector magnitude over the physical mesh.
    """
    return float(np.sqrt(np.sum(weights[:, None] * np.abs(values)**2)))


def measure_solution(engine, phys, example):
    """
    Sample solved fields and compare with independent traveling waves.
    """
    import mfem.ser as mfem
    from petram.phys.phys_const import epsilon0, mu0

    _, solutions, _, _, _, _, names = engine.assembled_blocks
    fields = []
    for j, name in enumerate(phys.dep_vars[:3]):
        fes = engine.get_fes(phys, j)
        values = solutions[0][names.index(name), 0].toarray().ravel()
        real = mfem.GridFunction(fes)
        imag = mfem.GridFunction(fes)
        real.GetDataArray()[:] = values.real
        imag.GetDataArray()[:] = values.imag
        fields.append((real, imag))
    mesh = fields[0][0].FESpace().GetMesh()

    def sample(element, coordinate):
        point = mfem.IntegrationPoint()
        point.Set1(float(coordinate))
        return np.array([real.GetValue(element, point) +
                         1j*imag.GetValue(element, point)
                         for real, imag in fields])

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
            electric.append(sample(element, coordinate))
    x, weights, electric = np.array(x), np.array(weights), np.array(electric)

    def endpoint(element, coordinate):
        point = mfem.IntegrationPoint()
        point.Set1(float(coordinate))
        return mesh.GetElementTransformation(element).Transform(point)[0]

    left_edge = endpoint(0, 0.)
    interface_case = example != 'em1d_planewave'
    domain = phys['Domain']
    left_material = domain['Vac2' if interface_case else 'Vac1']
    eps1, mu1, sigma, ky, kz = left_material.vt.make_value_or_expression(
        left_material)
    assert sigma == 0, 'The analytical reference assumes zero conductivity'
    _, omega = phys.get_freq_omega()

    port = phys['Boundary']['Port1']
    amp, phase, port_eps, port_mu, port_sigma, port_ky, port_kz = (
        port.vt.make_value_or_expression(port))
    assert port_sigma == 0
    np.testing.assert_allclose([port_eps, port_mu, port_ky, port_kz],
                               [eps1, mu1, ky, kz])
    amp = np.asarray(amp)*np.exp(1j*np.deg2rad(phase))
    right_port = phys['Boundary']['Port2']
    right_amp, _, port_eps, port_mu, port_sigma, port_ky, port_kz = (
        right_port.vt.make_value_or_expression(right_port))
    assert port_sigma == 0
    np.testing.assert_array_equal(right_amp, [0, 0])

    beta1 = np.sqrt(omega**2*epsilon0*mu0*eps1*mu1 - ky**2 - kz**2)
    forward = np.exp(1j*beta1*(x-left_edge))
    ideal = np.zeros_like(electric)
    if not interface_case:
        np.testing.assert_allclose([port_eps, port_mu, port_ky, port_kz],
                                   [eps1, mu1, ky, kz])
        polarization = np.r_[-(ky*amp[0]+kz*amp[1])/beta1, amp]
        ideal[:] = forward[:, None]*polarization
        basis = np.column_stack((forward, np.conj(forward)))
        coefficients = np.linalg.lstsq(
            basis*np.sqrt(weights[:, None]),
            electric*np.sqrt(weights[:, None]), rcond=None)[0]
        expected = np.vstack((polarization, np.zeros(3)))
        amplitude_error = np.linalg.norm(coefficients-expected)/np.linalg.norm(expected)
        trace_error = None
    else:
        right_material = domain['Vac1']
        eps2, mu2, sigma, ky2, kz2 = right_material.vt.make_value_or_expression(
            right_material)
        assert sigma == 0
        np.testing.assert_allclose([ky2, kz2, port_eps, port_mu, port_ky, port_kz],
                                   [ky, kz, eps2, mu2, ky, kz])
        assert kz == 0 and amp[1] == 0, 'The interface reference is TM with kz=0'
        # The mesh is aligned with the material interface.
        transition = [element for element in range(1, mesh.GetNE())
                      if mesh.GetAttribute(element) != mesh.GetAttribute(element-1)]
        assert len(transition) == 1
        right_element = transition[0]
        interface = endpoint(right_element, 0.)
        beta2 = np.sqrt(omega**2*epsilon0*mu0*eps2*mu2-ky**2)
        admittance1 = omega*epsilon0*eps1/beta1
        admittance2 = omega*epsilon0*eps2/beta2
        reflection = (admittance1-admittance2)/(admittance1+admittance2)
        reflected = reflection*np.exp(2j*beta1*(interface-left_edge))/forward
        transmitted = ((1+reflection)*np.exp(1j*beta1*(interface-left_edge)) *
                       np.exp(1j*beta2*(x-interface)))
        left = x < interface
        ideal[left, 1] = amp[0]*(forward+reflected)[left]
        ideal[left, 0] = amp[0]*ky/beta1*(-forward+reflected)[left]
        ideal[~left, 1] = amp[0]*transmitted[~left]
        ideal[~left, 0] = -ky/beta2*ideal[~left, 1]

        fitted, expected = [], []
        for mask, beta, origin, amplitudes in (
                (left, beta1, left_edge,
                 [amp[0], amp[0]*reflection*np.exp(2j*beta1*(interface-left_edge))]),
                (~left, beta2, interface,
                 [amp[0]*(1+reflection)*np.exp(1j*beta1*(interface-left_edge)), 0])):
            phase = np.exp(1j*beta*(x[mask]-origin))
            basis = np.column_stack((phase, 1/phase))
            fitted.extend(np.linalg.lstsq(
                basis*np.sqrt(weights[mask, None]),
                electric[mask, 1]*np.sqrt(weights[mask]), rcond=None)[0])
            expected.extend(amplitudes)
        amplitude_error = np.linalg.norm(np.array(fitted)-expected)/np.linalg.norm(expected)
        dx_left = eps1*sample(right_element-1, 1.)[0]
        dx_right = eps2*sample(right_element, 0.)[0]
        trace_error = float(abs(dx_left-dx_right)/max(abs(dx_left), abs(dx_right)))

    error = l2_norm(electric-ideal, weights)/l2_norm(ideal, weights)
    metrics = dict(elements=mesh.GetNE(), relative_l2_error=error,
                   relative_amplitude_error=float(amplitude_error),
                   relative_normal_displacement_jump=trace_error)
    np.savez('samples.npz', x=x, weights=weights, E=electric, ideal=ideal)
    Path('metrics.json').write_text(json.dumps(metrics, indent=2))
    print('METRICS', json.dumps(metrics), flush=True)


def solve_worker(example, mode, refinement):
    """
    Solve an in-memory constraint choice without changing the saved example.
    """
    import petram.mfem_config as config
    config.use_parallel = False
    os.environ['PETRAM_ARRAY_ID'] = '0'
    os.environ['PETRAM_ARRAY_COUNT'] = '1'
    import mfem.ser
    import petram.debug as debug
    from petram.engine import SerialEngine
    from petram.mesh.mesh_model import Mesh1D

    debug.set_debug_level(0)
    model = runpy.run_path('model.py', run_name='regression_model')['make_model']()
    model.root_path = os.getcwd()
    model.model_path = os.getcwd()
    phys = model['Phys']['EM1D1']
    constraint = phys['Domain']['Div1']
    constraint.enabled = mode != 'off'
    constraint.material_weighting = 0 if mode == 'divJ' else 1
    engine = SerialEngine(model=model)
    solvers = engine.run_build_ns(dir=os.getcwd())
    for node in model['Mesh'].walk():
        if isinstance(node, Mesh1D) and node.is_enabled():
            assert node.eval_strings()
            node.nsegs_txt = ','.join(str(n*refinement) for n in node.nsegs)
    for index, solver in enumerate(solvers):
        solver.run(engine, is_first=index == 0)
    assert ('psi' in phys.dep_vars) == (mode != 'off')
    measure_solution(engine, phys, example)


@pytest.fixture(scope='module')
def solution(tmp_path_factory):
    """
    Cache native solves so accuracy and equivalence tests share their results.
    """
    output = tmp_path_factory.mktemp('em1d_div')
    print(f'\nEM1D regression logs and samples: {output}', flush=True)
    cache = {}

    def solve(example, mode, refinement):
        key = (example, mode, refinement)
        if key not in cache:
            work = output/f'{example}_{mode}_x{refinement}'
            shutil.copytree(REPOSITORY/'examples'/example, work)
            environment = os.environ.copy()
            paths = [str(REPOSITORY/'python')]
            paths.extend(str(Path(p).resolve()) for p in
                         environment.get('PYTHONPATH', '').split(os.pathsep) if p)
            environment['PYTHONPATH'] = os.pathsep.join(paths)
            log = work/'run.log'
            with log.open('w') as stream:
                try:
                    result = subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), '--worker',
                         example, mode, str(refinement)], cwd=work, env=environment,
                        stdout=stream, stderr=subprocess.STDOUT, timeout=180)
                except subprocess.TimeoutExpired:
                    pytest.fail(f'Regression solve exceeded 180 seconds; see {log}')
            assert result.returncode == 0, f'Solve failed; see {log}\n{log.read_text()[-6000:]}'
            metrics = json.loads((work/'metrics.json').read_text())
            with np.load(work/'samples.npz') as data:
                samples = {name: data[name] for name in data.files}
            cache[key] = metrics, samples
        return cache[key]
    return solve


@pytest.mark.parametrize('example,mode', CASES,
                         ids=[f'{example}-{mode}' for example, mode in CASES])
def test_analytical_solution(example, mode, solution):
    """
    Check complex fields, wave amplitudes, interface traces, and convergence.
    """
    errors = []
    for refinement in (1, 2):
        metrics, _ = solution(example, mode, refinement)
        tolerance = 1e-5/refinement**3
        assert metrics['relative_l2_error'] < tolerance, metrics
        assert metrics['relative_amplitude_error'] < tolerance, metrics
        jump = metrics['relative_normal_displacement_jump']
        if jump is not None:
            assert jump < 3e-4/refinement**3, metrics
        errors.append(metrics['relative_l2_error'])
    # Ex is L2(p-1) with p=3, giving approximately cubic field convergence.
    assert errors[1] < errors[0]/4, errors


@pytest.mark.parametrize('example,mode', [(e, m) for e, m in CASES if m != 'off'])
def test_constraint_preserves_solution(example, mode, solution):
    """
    Check agreement as a secondary test alongside the analytical reference.
    """
    _, baseline = solution(example, 'off', 1)
    _, constrained = solution(example, mode, 1)
    np.testing.assert_array_equal(baseline['x'], constrained['x'])
    error = (l2_norm(constrained['E']-baseline['E'], baseline['weights']) /
             l2_norm(baseline['E'], baseline['weights']))
    assert error < 1e-9, error


if __name__ == '__main__' and sys.argv[1:2] == ['--worker']:
    solve_worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
