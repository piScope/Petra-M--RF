"""
Check planar modal port assembly against a matched parallel-plate guide.
"""
import numpy as np
import pytest

from petram.engine import SerialEngine
from petram.mesh.mesh_model import MFEMMesh, MeshFile
from petram.mfem_model import MFEM_ModelRoot
from petram.phys.em2d.em2d_floquet import EM2D_Floquet
from petram.phys.em2d.em2d_model import EM2D
from petram.phys.em2d.em2d_pec import EM2D_PEC
from petram.phys.em2d.em2d_port import EM2D_Port
from petram.phys.em2d.em2d_vac import EM2D_Vac
from petram.phys.phys_const import epsilon0, mu0
from petram.sol.probe import load_probe
from petram.solver.parametric import Parametric
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU


LENGTH = .085
GAP = .055
FREQUENCY = 6.e9
CONDUCTIVITY = .015


def _write_mesh(mfem, directory, angle):
    mesh = mfem.Mesh.MakeCartesian2D(26, 13, mfem.Element.QUADRILATERAL, True, LENGTH, GAP)
    apertures = {}
    for index in range(mesh.GetNBE()):
        axial = [mesh.GetVertexArray(v)[0] for v in mesh.GetBdrElementVertices(index)]
        for end in (0., LENGTH):
            if np.allclose(axial, end):
                apertures[end] = mesh.GetBdrAttribute(index)
    cos, sin = np.cos(angle), np.sin(angle)
    rotation = np.array([[cos, -sin], [sin, cos]])
    for index in range(mesh.GetNV()):
        vertex = mesh.GetVertexArray(index)
        vertex[:] = rotation @ vertex
    mesh.Print(str(directory / 'plate.mesh'))
    return apertures


def _model(directory, apertures, kz, filtered, phase=None):
    model = MFEM_ModelRoot()
    model.root_path = model.model_path = str(directory)
    general = model['General']
    general.ns_name = 'global'
    general.ns_string = 'from petram.phys.common.rf_port_scanner import PortScan\n'
    mesh = model['Mesh'].add_node('Mesh1', MFEMMesh)
    mesh_file = mesh.add_node('MeshFile1', MeshFile)
    mesh_file.path = str(directory / 'plate.mesh')
    mesh_file.refine = 0

    physics = model['Phys'].add_node('EM2D1', EM2D)
    physics.freq_txt = str(FREQUENCY)
    physics.order_txt = '3'
    physics.coeffnorm_txt = str(mu0)
    material = physics['Domain'].add_node('Fill', EM2D_Vac)
    material.sel_index_txt = '1'
    material.sigma_txt = str(CONDUCTIVITY)
    material.Nz_txt = str(kz)
    boundary = physics['Boundary']
    if phase is None:
        boundary.add_node('Walls', EM2D_PEC).sel_index_txt = 'remaining'
        modes = ['TEM' if kz == 0 else 'TE(0,0)', 'TE(1,0)', 'TM(1,0)', 'TE(3,0)']
    else:
        floquet = physics['Pair'].add_node('PeriodicSides', EM2D_Floquet)
        floquet.sel_index_txt = '1,3'
        floquet.src_index_txt = '3'
        floquet.dphase_txt = str(phase)
        floquet.tol_txt = '1e-9'
        modes = ['TE(0,0)', 'TM(0,0)', 'TE(0,-1)', 'TM(0,1)', 'TE(0,2)']
    ports = []
    for index, end in enumerate((0., LENGTH), 1):
        port = boundary.add_node(f'Port{index}', EM2D_Port)
        port.port_idx = index
        port.modemn = 'Parallel-plate(MM)' if phase is None else 'Floquet(MM)'
        port.sel_index_txt = str(apertures[end])
        port.sigma_txt = str(CONDUCTIVITY)
        port.kz_txt = str(kz)
        port.mode_settings = {
            'retained': ' '.join(modes), 'candidate_count': None,
            'excitation': {mode: {'power': '0', 'phase': '0'} for mode in modes},
        }
        ports.append(port)
    ports[0].mode_settings['excitation'][modes[0]] = {'power': '4', 'phase': '37'}
    step = model['Solver'].add_node('Parametric1', Parametric)
    step.assembly_method = 1
    step.scanner = 'PortScan([2, 1], propagating_only=True)' if filtered else 'PortScan()'
    stationary = step.add_node('Stationary1', StdSolver)
    stationary.phys_model = 'EM2D1'
    stationary.add_node('SuperLU1', SuperLU)
    return model, ports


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
    import mfem.ser as mfem

    apertures = _write_mesh(mfem, tmp_path, angle)
    model, ports = _model(tmp_path, apertures, kz, filtered, phase)
    original = ports[0].mode_settings
    model['General'].write_ns_script_data(dir=str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PETRAM_ARRAY_ID', '0')
    monkeypatch.setenv('PETRAM_ARRAY_COUNT', '1')
    engine = SerialEngine(model=model)
    solver, = engine.run_build_ns(dir=str(tmp_path))
    engine.run_verify_setting()
    solver.run(engine, is_first=True)
    assert ports[0].mode_settings is original
    assert next(iter(original['excitation'].values())) == {'power': '4', 'phase': '37'}
    _check(tmp_path, ports, kz, filtered, phase)


def test_verify_setting_reports_all_port_aperture_failures(tmp_path, monkeypatch):
    import mfem.ser as mfem

    apertures = _write_mesh(mfem, tmp_path, angle=0.)
    model, ports = _model(tmp_path, apertures, kz=24., filtered=False)
    unused_pair = model['Phys']['EM2D1']['Pair'].add_node('UnusedPair', EM2D_Floquet)
    unused_pair.sel_index_txt = ''
    unused_pair.src_index_txt = ''
    model['General'].write_ns_script_data(dir=str(tmp_path))
    monkeypatch.chdir(tmp_path)
    engine = SerialEngine(model=model)
    engine.run_build_ns(dir=str(tmp_path))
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
