"""
Regression for independent guides in the public EM3D PortArray example.
"""
from pathlib import Path
import runpy

import numpy as np
import pytest

from petram.engine import SerialEngine
from petram.phys.phys_const import epsilon0, mu0
from petram.sol.probe import load_probe
from petram.solver.superlu_model import SuperLU


REPOSITORY = Path(__file__).resolve().parents[2]
EXAMPLE = REPOSITORY / 'examples' / 'em3d_portarray'


def _solve(directory: Path, monkeypatch: pytest.MonkeyPatch,
           powers: str) -> dict[str, np.ndarray]:
    directory.mkdir()
    monkeypatch.chdir(directory)
    monkeypatch.setenv('PETRAM_ARRAY_ID', '0')
    monkeypatch.setenv('PETRAM_ARRAY_COUNT', '1')
    model = runpy.run_path(str(EXAMPLE / 'model.py'),
                           run_name='example_model')['make_model']()
    model.root_path = str(directory)
    model.model_path = str(directory)
    phys = model['Phys']['EM3D1']
    ports = phys['Boundary']
    ports['PortArray1'].inc_amp_txt = powers
    ports['PortArray1'].inc_phase_txt = '30'
    ports['PortArray1'].inc_dphase_txt = '75'
    ports['PortArray2'].inc_amp_txt = '0, 0'

    stationary = model['Solver']['SolveStep1']['StdSolver1']
    del stationary['MUMPS1']
    stationary.add_node('SuperLU1', SuperLU)
    engine = SerialEngine(model=model)
    (solver,) = engine.run_build_ns(dir=str(EXAMPLE))
    solver.run(engine, is_first=True)
    result = {}
    for name in ('E_port_1_2', 'E_port_2_2'):
        result[name] = engine.sol_extra[name][name].ravel()
        _, saved = load_probe(str(directory / f'probe_{name}'))
        assert saved.shape == (2, 1)
        np.testing.assert_allclose(saved[:, 0], result[name], rtol=0, atol=1e-12)
    return result


def test_portarray_disjoint_guides(tmp_path: Path,
                                   monkeypatch: pytest.MonkeyPatch) -> None:
    # TE10 in vacuum, width 0.05 m, height 0.005 m, length 0.2 m.
    omega = 2*np.pi*5e9
    beta = np.sqrt(omega**2*epsilon0*mu0 - (np.pi/.05)**2)
    transmission = -np.exp(1j*beta*.2)
    for label, powers in (('both', [4., 1.]), ('first', [4., 0.]),
                          ('second', [0., 1.])):
        result = _solve(tmp_path / label, monkeypatch, repr(powers))
        incident = np.sqrt(powers)*np.exp(1j*np.deg2rad([30., 105.]))
        np.testing.assert_allclose(result['E_port_1_2'], 0, atol=.005)
        np.testing.assert_allclose(result['E_port_2_2'], transmission*incident,
                                   rtol=0, atol=.012)
        # The guides are disconnected, so isolation is independent of
        # the discretization error in the driven guide's propagation phase.
        for values in result.values():
            np.testing.assert_allclose(values[incident == 0], 0., atol=1.e-12)
