"""
Check planar modal port assembly against a matched parallel-plate guide.
"""
from pathlib import Path

import numpy as np
import pytest

from petram.engine import SerialEngine
from petram.mesh.mesh_model import MeshFile
from petram.model import load_model_json
from petram.phys.em2d.em2d_floquet import EM2D_Floquet
from petram.phys.phys_const import epsilon0, mu0
from petram.sol.probe import load_probe


REPOSITORY = Path(__file__).resolve().parents[2]
LENGTH = .085
GAP = .055
FREQUENCY = 6.e9
CONDUCTIVITY = .015


def _model(directory: Path, kz: float, filtered: bool, phase: float | None = None):
    example = REPOSITORY / 'examples' / (
        'em2d_portscan' if phase is None else 'em2d_portscan_floquet')
    model = load_model_json(example / 'model.json')
    model.root_path = model.model_path = str(directory)
    physics = model['Phys']['EM2D1']
    ports = [physics['Boundary']['Port1'], physics['Boundary']['Port2']]
    if phase is None and kz == 0:
        physics['Domain']['Fill'].Nz_txt = str(kz)
        for port in ports:
            port.kz_txt = str(kz)
            settings = port.mode_settings
            settings['retained'] = settings['retained'].replace('TE(0,0)', 'TEM')
            settings['excitation']['TEM'] = settings['excitation'].pop('TE(0,0)')
    if phase is not None:
        ports[0].mode_settings['excitation']['TE(0,0)'] = {'power': '4', 'phase': '37'}
    if not filtered and phase is None:
        model['Solver']['Parametric1'].scanner = 'PortScan()'
    return model, ports, example


def _rotate_mesh(model, directory: Path, angle: float) -> None:
    mesh_group = model['Mesh']['Mesh1']
    mesh = mesh_group['Mesh2D1'].run_serial()
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos, -sin], [sin, cos]])
    for index in range(mesh.GetNV()):
        vertex = mesh.GetVertexArray(index)
        vertex[:] = rotation @ vertex
    mesh.Print(str(directory / 'rotated.mesh'))
    del mesh_group['Mesh2D1']
    mesh_file = mesh_group.add_node('MeshFile1', MeshFile)
    mesh_file.path = str(directory / 'rotated.mesh')
    mesh_file.refine = 0


def _check(directory, ports, kz, filtered, phase=None, probe='probe_Smat'):
    channels = [port.get_probes() for port in ports]
    cases = channels[1] + channels[0] if filtered else channels[0] + channels[1]
    outputs = channels[1][:3] + channels[0][:3] if filtered else cases
    for filename, names in (('cases.Parametric1.txt', cases), ('solmetadata_Smat_channels.txt', outputs)):
        assert [line.split(' : ', 1)[1] for line in (directory / filename).read_text().splitlines()] == names
    omega = 2*np.pi*FREQUENCY
    if phase is None:
        transverse = np.array([0, 1, 1, 3])*np.pi/GAP
    else:
        transverse = (2*np.pi*np.array([0, 0, -1, 1, 2])-np.deg2rad(phase))/GAP
    transverse = transverse[:len(outputs)//2]
    beta = np.sqrt(omega**2*mu0*(epsilon0 + 1j*CONDUCTIVITY/omega) - kz**2 - transverse**2)
    transmission = np.diag(np.exp(1j*beta*LENGTH))
    zeros = np.zeros_like(transmission)
    reference = np.block([[zeros, transmission], [transmission, zeros]])
    _, columns = load_probe(str(directory / probe))
    matrix = columns.T
    print('Maximum complex matrix difference:', np.max(abs(matrix-reference)))
    np.testing.assert_allclose(matrix, reference, atol=2e-5, rtol=0.)


@pytest.mark.parametrize(('kz', 'filtered', 'angle', 'phase'), [
    (0., False, 0., None), (24., True, .29, None), (18., False, 0., 26.),
])
def test_planar_port_scan(tmp_path, monkeypatch, kz, filtered, angle, phase):
    model, ports, example = _model(tmp_path, kz, filtered, phase)
    original = ports[0].mode_settings
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PETRAM_ARRAY_ID', '0')
    monkeypatch.setenv('PETRAM_ARRAY_COUNT', '1')
    engine = SerialEngine(model=model)
    solver, = engine.run_build_ns(dir=str(example))
    if angle:
        _rotate_mesh(model, tmp_path, angle)
    engine.run_verify_setting()
    solver.run(engine, is_first=True)
    assert ports[0].mode_settings is original
    assert original['excitation'][original['retained'].split()[0]] == {'power': '4', 'phase': '37'}
    if angle:
        mesh = engine.emeshes[0]
        vertices = np.array([mesh.GetVertexArray(i).copy() for i in range(mesh.GetNV())])
        axis = np.array([np.cos(angle), np.sin(angle)])
        normal = np.array([-axis[1], axis[0]])
        np.testing.assert_allclose(np.ptp(vertices @ axis), LENGTH, atol=1e-12)
        np.testing.assert_allclose(np.ptp(vertices @ normal), GAP, atol=1e-12)
    _check(tmp_path, ports, kz, filtered, phase)


def test_verify_setting_reports_all_port_aperture_failures(tmp_path, monkeypatch):
    model, ports, example = _model(tmp_path, kz=24., filtered=False)
    unused_pair = model['Phys']['EM2D1']['Pair'].add_node('UnusedPair', EM2D_Floquet)
    unused_pair.sel_index_txt = ''
    unused_pair.src_index_txt = ''
    monkeypatch.chdir(tmp_path)
    engine = SerialEngine(model=model)
    engine.run_build_ns(dir=str(example))
    for port, kz in zip(ports, ('25.', '26.')):
        port.kz_txt = kz

    engine.run_verify_setting()
    retained = ports[0].mode_settings['retained']
    ports[0].mode_settings['retained'] = 'TM(0,0)'
    with pytest.raises(AssertionError, match='Port1:Choose TE'):
        engine.run_verify_setting()
    ports[0].mode_settings['retained'] = retained
    engine.run_mesh_serial()
    with pytest.raises(AssertionError) as failure:
        engine.run_verify_setting()
    assert str(failure.value).splitlines() == [
        'root.Phys.EM2D1.Boundary.Port1:Port kz=25 1/m must match the adjoining domain kz=24 1/m.',
        'root.Phys.EM2D1.Boundary.Port2:Port kz=26 1/m must match the adjoining domain kz=24 1/m.',
    ]

    for port in ports:
        port.kz_txt = '24.'
    engine.run_verify_setting()

    ports[0].modemn = 'Floquet(MM)'
    ports[0].mode_settings['retained'] = 'TE(0,0)'
    with pytest.raises(AssertionError, match=r'Port1:Floquet\(MM\) requires'):
        engine.run_verify_setting()
