"""
Check EM3D div(J)=0 against layered plane waves with PML and Floquet faces.

Run with ``python -m pytest tests/regression/test_em3d_div.py -v -s``.
Each solve uses two MPI ranks and a copied example. The analytical reference
includes the finite PML's PMC termination and is independent of RF assembly.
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
MATERIALS = [('vacuum', 1, 1), ('dielectric', 4, 1), ('magnetic', 1, 4)]
CASES = [(name, eps, mu, mode) for name, eps, mu in MATERIALS
         for mode in ('off', 'divJ')]
# Coarse and saved-mesh bounds; the coarser PML resolves shorter wavelengths
# less accurately when epsilon or mu increases.
ERROR_BOUNDS = {
    'bulk_relative_l2_error': (.06, .01),
    'pml_relative_l2_error': (.16, .03),
    'relative_wave_amplitude_error': (.05, .01),
    'reflection_amplitude_error': (.02, .005),
    'transmission_amplitude_error': (.08, .01),
    'normal_displacement_jump': (.24, .06),
    'y_periodic_error': (1e-6, 1e-6),
    'z_periodic_error': (1e-6, 1e-6),
}


def solve_worker(mode, level):
    """
    Run the copied example on two MPI ranks with explicit material inputs.
    """
    import petram.mfem_config as config
    config.use_parallel = True
    os.environ['PETRAM_ARRAY_ID'] = '0'
    os.environ['PETRAM_ARRAY_COUNT'] = '1'
    import mfem.par
    from mpi4py import MPI
    import petram.debug as debug
    from petram.engine import ParallelEngine

    debug.set_debug_level(0)
    model = runpy.run_path('model.py', run_name='regression_model',
                           init_globals={'use_parallel': True})['make_model']()
    model.root_path = os.getcwd()
    model.model_path = os.getcwd()
    phys = model['Phys']['EM3D1']
    constraint = phys['Domain']['Div1']
    constraint.enabled = mode == 'divJ'
    constraint.material_weighting = 0
    engine = ParallelEngine(model=model)
    solvers = engine.run_build_ns(dir=os.getcwd())
    mesh = model['Mesh']['MFEMMesh1']['Mesh3D']
    assert mesh.eval_strings()
    if level == 'coarse':
        for axis in 'xyz':
            counts = getattr(mesh, axis+'nsegs')
            setattr(mesh, axis+'nsegs_txt',
                    ','.join(str((n+1)//2) for n in counts))
    for index, solver in enumerate(solvers):
        solver.run(engine, is_first=index == 0)
    assert ('psi' in phys.dep_vars) == (mode == 'divJ')
    assert MPI.COMM_WORLD.size == 2

    if MPI.COMM_WORLD.rank == 0:
        ns = runpy.run_path('global_ns.py')
        left = phys['Domain']['Vac3']
        right = phys['Domain']['Vac2']
        absorber = phys['Domain']['Vac1']
        pml = absorber['LinearPML1']
        materials = []
        for domain in (left, right, absorber):
            materials.append([complex(eval(getattr(domain, key+'_txt'), ns))
                              for key in ('epsilonr', 'mur', 'sigma')])
        assert materials[0] == materials[2], 'PML must match the left medium'
        assert all(values[2] == 0 for values in materials)
        assert all(value.imag == 0 for values in materials for value in values)
        metadata = dict(
            lengths=mesh.xlength, periods=[sum(mesh.ylength), sum(mesh.zlength)],
            omega=float(ns['omega1']),
            ky=float(ns['k1y']), kz=float(ns['k1z']),
            epsilon=[values[0].real for values in materials[:2]],
            mu=[values[1].real for values in materials[:2]],
            stretch=[pml.stretch.real, pml.stretch.imag],
            pml_order=float(pml.s_order),
            mpi_ranks=MPI.COMM_WORLD.size,
            multiplier=mode == 'divJ')
        assert pml.stretch_dir == [True, False, False]
        assert metadata['pml_order'] == 1
        assert mesh.mesh_x0 == [0., 0., 0.]
        Path('inputs.json').write_text(json.dumps(metadata, indent=2))
    MPI.COMM_WORLD.Barrier()


def analytical_solution(points, inputs):
    """
    Solve TE/TM continuity, left PMC, and prescribed right tangential E.
    """
    from petram.phys.phys_const import epsilon0, mu0

    a, b, end = np.cumsum(inputs['lengths'])
    stretch = complex(*inputs['stretch'])
    omega, ky, kz = (inputs[key] for key in ('omega', 'ky', 'kz'))
    kt = np.hypot(ky, kz)
    epsilon = epsilon0*np.array(inputs['epsilon'])
    mu = mu0*np.array(inputs['mu'])
    beta = np.sqrt(omega**2*epsilon*mu-kt**2)
    # u(x)=x in the physical region; the PML occupies 0<x<a.
    u0 = -stretch*a/2
    x = points[:, 0]
    pml = x < a
    left = x < b
    u = x.astype(complex)
    u[pml] -= stretch*(x[pml]-a)**2/(2*a)
    derivative = np.ones(len(x), complex)
    derivative[pml] -= stretch*(x[pml]-a)/a
    transverse = [np.array([ky, kz])/kt, np.array([-kz, ky])/kt]
    reference = np.zeros((len(points), 3), complex)
    coefficients = []
    for pol, tangent in zip(('TM', 'TE'), transverse):
        admittance = omega*epsilon/beta if pol == 'TM' else beta/(omega*mu)
        # Unknowns: (+x, -x) amplitudes in the left medium, then the right.
        matrix = np.array([
            [np.exp(1j*beta[0]*(u0-b)), -np.exp(-1j*beta[0]*(u0-b)), 0, 0],
            [1, 1, -1, -1],
            [admittance[0], -admittance[0], -admittance[1], admittance[1]],
            [0, 0, np.exp(1j*beta[1]*(end-b)), np.exp(-1j*beta[1]*(end-b))]])
        # The saved source prescribes Ey=exp(i*ky*y+i*kz*z), Ez=0.
        coeff = np.linalg.solve(matrix, [0, 0, 0, tangent[0]])
        coefficients.append(coeff)
        for region, mask in enumerate((left, ~left)):
            forward = coeff[2*region]*np.exp(1j*beta[region]*(u[mask]-b))
            backward = coeff[2*region+1]*np.exp(-1j*beta[region]*(u[mask]-b))
            reference[mask, 1:] += (forward+backward)[:, None]*tangent
            if pol == 'TM':
                reference[mask, 0] = (-derivative[mask]*kt/beta[region] *
                                      (forward-backward))
    phase = np.exp(1j*(ky*points[:, 1]+kz*points[:, 2]))
    return reference*phase[:, None], np.array(coefficients), beta, transverse


def measure_worker():
    """
    Read both saved partitions serially, retaining native objects while used.
    """
    import petram.mfem_config as config
    config.use_parallel = False
    import mfem.ser as mfem

    inputs = json.loads(Path('inputs.json').read_text())
    assert inputs['epsilon'] == [float(os.environ['EPS2']), 1.], inputs
    assert inputs['mu'] == [float(os.environ['MU2']), 1.], inputs
    a, interface, end = np.cumsum(inputs['lengths'])
    nodes, gauss_weights = np.polynomial.legendre.leggauss(3)
    nodes, gauss_weights = (nodes+1)/2, gauss_weights/2
    points, weights, electric = [], [], []
    traces = {axis: {0: {}, 1: {}} for axis in (1, 2)}
    displacement = {0: {}, 1: {}}
    value = mfem.Vector(3)
    elements = 0
    for rank in range(inputs['mpi_ranks']):
        suffix = f'.{rank:06d}'
        mesh = mfem.Mesh('solmesh_0'+suffix, 1, 0, False)
        real = mfem.GridFunction(mesh, 'solr_E_0'+suffix)
        imag = mfem.GridFunction(mesh, 'soli_E_0'+suffix)
        elements += mesh.GetNE()

        def sample(element, point):
            real.GetVectorValue(element, point, value)
            result = value.GetDataArray().astype(complex)
            imag.GetVectorValue(element, point, value)
            return result+1j*value.GetDataArray()

        def sample_physical(element, point):
            transform = mesh.GetElementTransformation(element)
            inverse = mfem.InverseElementTransformation(transform)
            vector = mfem.Vector(point)
            local = mfem.IntegrationPoint()
            assert inverse.Transform(vector, local) == 0
            return sample(element, local)

        for element in range(mesh.GetNE()):
            transform = mesh.GetElementTransformation(element)
            for iu, u in enumerate(nodes):
                for iv, v in enumerate(nodes):
                    for iw, w in enumerate(nodes):
                        point = mfem.IntegrationPoint()
                        point.Set3(float(u), float(v), float(w))
                        transform.SetIntPoint(point)
                        points.append(transform.Transform(point).copy())
                        weights.append(gauss_weights[iu]*gauss_weights[iv] *
                                       gauss_weights[iw]*transform.Weight())
                        electric.append(sample(element, point))
            vertices = np.array([mesh.GetVertexArray(j).copy()
                                 for j in mesh.GetElementVertices(element)])
            for side, bound in ((0, vertices[:, 0].max()),
                                (1, vertices[:, 0].min())):
                if abs(bound-interface) < 1e-12:
                    center = vertices.mean(axis=0)
                    center[0] = interface
                    key = tuple(np.round(center[1:], 12))
                    displacement[side][key] = (inputs['epsilon'][side] *
                                               sample_physical(element, center)[0])

        for boundary in range(mesh.GetNBE()):
            attr = mesh.GetBdrAttribute(boundary)
            if not 5 <= attr <= 16:
                continue
            axis = 1 if attr <= 10 else 2
            side = int(attr in ([8, 9, 10] if axis == 1 else [14, 15, 16]))
            point = mfem.IntegrationPoint()
            point.Set2(.5, .5)
            transform = mesh.GetBdrElementTransformation(boundary)
            position = transform.Transform(point).copy()
            element, _ = mesh.GetBdrElementAdjacentElement(boundary)
            key = tuple(np.round(np.delete(position, axis), 12))
            traces[axis][side][key] = sample_physical(element, position)[
                [0, 2] if axis == 1 else [0, 1]]

    points, weights, electric = np.array(points), np.array(weights), np.array(electric)
    order = np.lexsort((points[:, 2], points[:, 1], points[:, 0]))
    points, weights, electric = points[order], weights[order], electric[order]
    reference, coefficients, beta, transverse = analytical_solution(points, inputs)
    metrics = dict(elements=elements, mpi_ranks=inputs['mpi_ranks'],
                   multiplier=inputs['multiplier'])
    for name, mask in (('bulk', points[:, 0] > a), ('pml', points[:, 0] < a)):
        metrics[name+'_relative_l2_error'] = float(np.sqrt(
            np.sum(weights[mask, None]*abs(electric[mask]-reference[mask])**2) /
            np.sum(weights[mask, None]*abs(reference[mask])**2)))

    phase = np.exp(1j*(inputs['ky']*points[:, 1]+inputs['kz']*points[:, 2]))
    fitted = np.zeros_like(coefficients)
    for pol, tangent in enumerate(transverse):
        for region, mask in enumerate(((points[:, 0] > a) & (points[:, 0] < interface),
                                       points[:, 0] > interface)):
            basis = np.column_stack((np.exp(1j*beta[region]*(points[mask, 0]-interface)),
                                     np.exp(-1j*beta[region]*(points[mask, 0]-interface))))
            target = electric[mask, 1:].dot(tangent)/phase[mask]
            fitted[pol, 2*region:2*region+2] = np.linalg.lstsq(
                basis*np.sqrt(weights[mask, None]),
                target*np.sqrt(weights[mask]), rcond=None)[0]
    metrics['relative_wave_amplitude_error'] = float(
        np.linalg.norm(fitted-coefficients)/np.linalg.norm(coefficients))
    metrics['reflection_amplitude_error'] = float(np.max(abs(
        fitted[:, 2]/fitted[:, 3]-coefficients[:, 2]/coefficients[:, 3])))
    metrics['transmission_amplitude_error'] = float(np.max(abs(
        fitted[:, 1]/fitted[:, 3]-coefficients[:, 1]/coefficients[:, 3])))
    for axis, wave_number in ((1, inputs['ky']), (2, inputs['kz'])):
        assert traces[axis][0].keys() == traces[axis][1].keys()
        keys = sorted(traces[axis][0])
        lower = np.array([traces[axis][0][key] for key in keys])
        upper = np.array([traces[axis][1][key] for key in keys])
        period = inputs['periods'][axis-1]
        metrics['yz'[axis-1]+'_periodic_error'] = float(
            np.linalg.norm(upper-np.exp(1j*wave_number*period)*lower) /
            np.linalg.norm(upper))
    assert displacement[0].keys() == displacement[1].keys()
    keys = sorted(displacement[0])
    left = np.array([displacement[0][key] for key in keys])
    right = np.array([displacement[1][key] for key in keys])
    metrics['normal_displacement_jump'] = float(
        np.linalg.norm(left-right)/np.sqrt((np.linalg.norm(left)**2+np.linalg.norm(right)**2)/2))
    np.savez_compressed('samples.npz', points=points, weights=weights,
                        E=electric, reference=reference,
                        fitted=fitted, coefficients=coefficients)
    Path('metrics.json').write_text(json.dumps(metrics, indent=2))
    print('METRICS', json.dumps(metrics), flush=True)


@pytest.fixture(scope='module')
def solution(tmp_path_factory):
    """
    Share twelve MPI solves between accuracy and constraint-comparison tests.
    """
    output = tmp_path_factory.mktemp('em3d_div')
    print(f'\nEM3D regression logs and samples: {output}', flush=True)
    launcher = shutil.which('mpiexec')
    assert launcher is not None, 'EM3D regression requires mpiexec and parallel MFEM'
    cache = {}

    def solve(name, eps, mu, mode, level):
        key = (name, mode, level)
        if key not in cache:
            work = output/f'{name}_{mode}_{level}'
            shutil.copytree(REPOSITORY/'examples'/'em3d_planewave_pml_floquet', work)
            environment = os.environ.copy()
            paths = [str(REPOSITORY/'python')]
            paths.extend(str(Path(p).resolve()) for p in
                         environment.get('PYTHONPATH', '').split(os.pathsep) if p)
            environment.update(PYTHONPATH=os.pathsep.join(paths),
                               EPS2=str(eps), MU2=str(mu))
            commands = [
                ('solve.log', [launcher, '-n', '2', sys.executable, '-u',
                               str(Path(__file__).resolve()), '--solve', mode, level]),
                ('measure.log', [sys.executable, '-u', str(Path(__file__).resolve()),
                                 '--measure'])]
            for filename, command in commands:
                log = work/filename
                with log.open('w') as stream:
                    try:
                        result = subprocess.run(command, cwd=work, env=environment,
                                                stdout=stream, stderr=subprocess.STDOUT,
                                                timeout=900)
                    except subprocess.TimeoutExpired:
                        pytest.fail(f'Regression exceeded 900 seconds; see {log}')
                assert result.returncode == 0, f'Worker failed; see {log}\n{log.read_text()[-6000:]}'
            metrics = json.loads((work/'metrics.json').read_text())
            with np.load(work/'samples.npz') as data:
                samples = {name: data[name] for name in data.files}
            cache[key] = metrics, samples
        return cache[key]
    return solve


@pytest.mark.parametrize('name,eps,mu,mode', CASES,
                         ids=[f'{name}-{mode}' for name, _, _, mode in CASES])
def test_analytical_solution(name, eps, mu, mode, solution):
    """
    Check independent complex fields, wave amplitudes, traces, and convergence.
    """
    results = [solution(name, eps, mu, mode, level)[0]
               for level in ('coarse', 'saved')]
    for index, metrics in enumerate(results):
        assert metrics['mpi_ranks'] == 2
        assert metrics['multiplier'] == (mode == 'divJ')
        for key, bounds in ERROR_BOUNDS.items():
            assert metrics[key] < bounds[index], metrics
    errors = [metrics['bulk_relative_l2_error'] for metrics in results]
    assert errors[1] < errors[0]/2, errors


@pytest.mark.parametrize('name,eps,mu', MATERIALS,
                         ids=[name for name, _, _ in MATERIALS])
def test_constraint_preserves_solution(name, eps, mu, solution):
    """
    Allow discretization differences while checking the same physical solution.
    """
    _, baseline = solution(name, eps, mu, 'off', 'saved')
    _, constrained = solution(name, eps, mu, 'divJ', 'saved')
    np.testing.assert_allclose(baseline['points'], constrained['points'], atol=1e-12, rtol=0)
    error = np.sqrt(np.sum(baseline['weights'][:, None]*abs(constrained['E']-baseline['E'])**2) /
                    np.sum(baseline['weights'][:, None]*abs(baseline['E'])**2))
    assert error < .01, error


if __name__ == '__main__':
    if sys.argv[1:2] == ['--solve']:
        solve_worker(sys.argv[2], sys.argv[3])
    elif sys.argv[1:] == ['--measure']:
        measure_worker()
