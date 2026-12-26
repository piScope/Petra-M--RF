"""
Regressions for modal S-matrix collection and use by EM3D PortLoad.
"""
from pathlib import Path

import numpy as np

from petram.engine import SerialEngine
from petram.model import load_model_json
from petram.phys.em3d.em3d_portload import EM3D_PortLoad
from petram.phys.phys_const import epsilon0, mu0
from petram.sol.probe import load_probe
from petram.solver.solver_model import SolveStep
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU


REPOSITORY = Path(__file__).resolve().parents[2]


def _waveguide_model(order):
    example = REPOSITORY / 'examples' / 'em3d_freq_portscan_mm'
    model = load_model_json(example / 'model.json')
    guide = model['Mesh']['MeshGroup1']['MeshFile1']
    guide.path = str(REPOSITORY / 'mesh' / 'waveguide.mesh')
    model['Phys']['EM3D1'].order_txt = str(order)
    return model, example


def _solve(model, example, directory, monkeypatch):
    directory.mkdir()
    monkeypatch.chdir(directory)
    monkeypatch.setenv('PETRAM_ARRAY_ID', '0')
    monkeypatch.setenv('PETRAM_ARRAY_COUNT', '1')
    engine = SerialEngine(model=model)
    (solver,) = engine.run_build_ns(dir=str(example))
    solver.run(engine, is_first=True)
    return engine


def _set_port_modes(model, incident):
    boundary = model['Phys']['EM3D1']['Boundary']
    for name, labels, amplitudes in (
        ('Port1', ('TE(1,0)', 'TE(2,0)', 'TE(3,0)'), (*incident, 0)),
        ('Port2', ('TE(2,0)', 'TE(3,0)', 'TE(1,0)'), (0, 0, 0)),
    ):
        boundary[name].mode_settings['Rect(MM)'] = {
            'retained': ' '.join(labels),
            'excitation': {
                label: {'power': str(float(abs(a)**2)),
                        'phase': str(float(np.angle(a, deg=True)))}
                for label, a in zip(labels, amplitudes)
            },
            'candidate_count': None,
        }
    return boundary


def test_portscan_to_portload(tmp_path, monkeypatch):
    scan_model, example = _waveguide_model(order=2)
    _set_port_modes(scan_model, (0, 0))
    outer = scan_model['Solver']['Parametric1']
    outer.scanner = 'Scan("freq1", [7e9])'
    outer['Parametric1'].scanner = (
        'PortScan([2, 1], propagating_only=True, convention="jwt")'
    )
    scan_directory = tmp_path / 'scan'
    _solve(scan_model, example, scan_directory, monkeypatch)
    case = scan_directory / 'case_0'
    case_labels = [line.split(' : ', 1)[1] for line in
                   (case / 'cases.Parametric1.txt').read_text().splitlines()]
    assert case_labels == ['E_port_2_TE_2_0', 'E_port_2_TE_3_0', 'E_port_2_TE_1_0',
                           'E_port_1_TE_1_0', 'E_port_1_TE_2_0', 'E_port_1_TE_3_0']
    labels = [line.split(' : ', 1)[1] for line in
              (case / 'solmetadata_Smat_channels.txt').read_text().splitlines()]
    assert labels == ['E_port_2_TE_2_0', 'E_port_2_TE_1_0',
                      'E_port_1_TE_1_0', 'E_port_1_TE_2_0']
    _, stored_columns = load_probe(str(case / 'probe_Smat'))
    stored = stored_columns.T
    assert stored.shape == (4, 4)
    _, field_columns = load_probe(str(case / 'probe_PointValue'))
    field_columns = field_columns.ravel()[[case_labels.index(name) for name in labels]]

    loaded, example = _waveguide_model(order=2)
    loaded['Phys']['EM3D1'].freq_txt = '7e9'
    incoming_left = np.array([.7+.4j, -.15+.28j])
    external_drive = np.array([.35-.2j, .2+.4j])
    boundary = _set_port_modes(loaded, incoming_left)
    load = boundary.add_node('PortLoad1', EM3D_PortLoad)
    load.port_id_txt = '[2]'
    load.port_s_txt = repr(stored.tolist())
    load.ext_drive_txt = repr(external_drive.tolist())
    load.propagating_only_txt = True
    load.smat_convention = 'jwt'
    solvers = loaded['Solver']
    del solvers['Parametric1']
    step = solvers.add_node('SolveStep1', SolveStep)
    stationary = step.add_node('Stationary1', StdSolver)
    stationary.phys_model = 'EM3D1'
    stationary.add_node('SuperLU1', SuperLU)
    engine = _solve(loaded, example, tmp_path / 'loaded', monkeypatch)

    # Solve the feedback algebra independently in [right modes, left modes]
    # order. The FEM guide and the external guide have the same response.
    native = stored.conj()
    right_reflection = native[:2, :2]
    to_right = native[:2, 2:]
    incoming_right = np.linalg.solve(
        np.eye(2) - right_reflection @ right_reflection,
        right_reflection @ to_right @ incoming_left + to_right @ external_drive,
    )
    outgoing = native @ np.r_[incoming_right, incoming_left]
    expected_circuit = native @ np.r_[outgoing[:2], external_drive]
    actual = np.array([engine.sol_extra[name][name].item() for name in labels])
    load_name, = load.get_probes()
    circuit = engine.sol_extra[load_name][load_name].ravel()
    np.testing.assert_allclose(actual, outgoing, atol=1e-9)
    np.testing.assert_allclose(circuit, np.insert(expected_circuit, 1, 0.), atol=1e-9)
    assert np.linalg.norm(outgoing[2:]) > .1
    expected_field = field_columns @ np.r_[incoming_right, incoming_left]
    point_value = engine.sol_extra['PointValue']['PointValue'].item()
    np.testing.assert_allclose(point_value, expected_field, rtol=1e-7, atol=1e-9)


def test_portscan_field_orders(tmp_path, monkeypatch):
    frequencies = np.array([5e9, 7e9, 9e9])
    # Use the physical mesh dimensions and independent lossless dispersion.
    beta = np.sqrt((2*np.pi*frequencies[:, None])**2*epsilon0*mu0
                   - (np.pi*np.arange(1, 3)/.06)**2)
    transmission = -np.exp(1j*.20*beta)
    phase_limits = (65., 5.9, .07)
    matrix_limits = (.95, .105, .0012)
    magnitude_limits = (.33, .004, 2e-6)
    for order in (1, 2, 3):
        model, example = _waveguide_model(order)
        outer = model['Solver']['Parametric1']
        outer.scanner = 'Scan("freq1", [5e9, 7e9, 9e9])'
        outer['Parametric1'].scanner = 'PortScan([1, 2])'
        directory = tmp_path / f'order_{order}'
        _solve(model, example, directory, monkeypatch)
        for index, reference in enumerate(transmission):
            probe = directory / f'case_{index}' / 'probe_Smat'
            _, columns = load_probe(str(probe))
            smat = columns.T
            t = np.diag(smat[2:, :2])
            diagonal = np.diag(reference)
            zero = np.zeros_like(diagonal)
            exact = np.block([[zero, diagonal], [diagonal, zero]])
            context = f'order {order}, {frequencies[index]/1e9:g} GHz'
            assert np.max(np.abs(np.angle(t/reference, deg=True))) < phase_limits[order-1], context
            assert np.max(np.abs(np.abs(t) - 1)) < magnitude_limits[order-1], context
            np.testing.assert_allclose(smat, exact, rtol=0, atol=matrix_limits[order-1],
                                       err_msg=context)
