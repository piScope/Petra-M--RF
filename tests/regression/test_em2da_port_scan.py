"""
Check EM2Da PortScan against the lossy circular waveguide example.
"""
from pathlib import Path
from shutil import copyfile

import numpy as np
import pytest
from scipy.constants import epsilon_0, mu_0
from scipy.special import jnp_zeros

from petram.engine import SerialEngine
from petram.model import load_model_json
from petram.sol.probe import load_probe
from petram.solver.parametric import Parametric
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU


EXAMPLE = Path(__file__).resolve().parents[2] / 'examples' / 'em2da_circular_port'


def _scan_model(example, namespace, scanner):
    copyfile(example / 'global_ns.dat', namespace / 'global_ns.dat')
    script = (example / 'global_ns.py').read_text()
    (namespace / 'global_ns.py').write_text(
        script + '\nfrom petram.phys.common.rf_port_scanner import PortScan\n')

    model = load_model_json(example / 'model.json')
    solvers = model['Solver']
    del solvers['SolveStep1']
    step = solvers.add_node('Parametric1', Parametric)
    step.assembly_method = 1
    step.scanner = scanner
    stationary = step.add_node('Stationary1', StdSolver)
    stationary.phys_model = 'EM2Da1'
    stationary.add_node('SuperLU1', SuperLU)

    boundary = model['Phys']['EM2Da1']['Boundary']
    ports = [boundary['Port1'], boundary['Port2']]
    return model, ports


def _labels(path):
    return [line.split(' : ', 1)[1] for line in path.read_text().splitlines()]


@pytest.mark.parametrize('propagating_only', [False, True])
def test_circular_port_scan(tmp_path, monkeypatch, propagating_only):
    namespace = tmp_path / 'namespace'
    namespace.mkdir()
    scanner = ('PortScan([2, 1], propagating_only=True, convention="jwt")'
               if propagating_only else 'PortScan()')
    model, ports = _scan_model(EXAMPLE, namespace, scanner)
    saved_drives = [port.mode_settings for port in ports]
    port_labels = [port.get_probes() for port in ports]

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PETRAM_ARRAY_ID', '0')
    monkeypatch.setenv('PETRAM_ARRAY_COUNT', '1')
    engine = SerialEngine(model=model)
    (solver,) = engine.run_build_ns(dir=str(namespace))
    solver.run(engine, is_first=True)
    for port, settings in zip(ports, saved_drives):
        assert port.mode_settings is settings
    assert saved_drives[0]['Circular(MM)']['excitation']['TE(1,1)']['power'] == '1'

    if propagating_only:
        cases = port_labels[1] + port_labels[0]
        channels = [port_labels[1][0], port_labels[0][0]]
    else:
        cases = port_labels[0] + port_labels[1]
        channels = cases
    assert len(cases) == 6
    assert _labels(tmp_path / 'cases.Parametric1.txt') == cases
    assert _labels(tmp_path / 'solmetadata_Smat_channels.txt') == channels

    _, columns = load_probe(str(tmp_path / 'probe_Smat'))
    smat = columns.T
    assert smat.shape == (len(channels), len(channels))
    # Independent TE11 propagation through the example's conductive fill.
    omega = 2*np.pi*10e9
    kc = jnp_zeros(1, 1)[0]/.01
    beta = np.sqrt(omega**2*mu_0*(epsilon_0 + 1j*.01/omega) - kc**2)
    transmission = np.exp(1j*beta*.20)
    if propagating_only:
        transmission = transmission.conjugate()
    indices = [channels.index(labels[0]) for labels in port_labels]
    np.testing.assert_allclose(
        smat[np.ix_(indices, indices)],
        [[0., transmission], [transmission, 0.]], atol=2e-6, rtol=0.)
    if not propagating_only:
        cross_mode = smat[np.ix_([1, 2, 4, 5], indices)]
        np.testing.assert_allclose(cross_mode, 0., atol=2e-6, rtol=0.)
