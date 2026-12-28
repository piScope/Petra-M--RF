"""
Compare coaxial EM2Da PortScan with the annular PEC eigenvalues.
"""
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import jv, jvp, yv, yvp

from petram.engine import SerialEngine
from petram.mesh.mesh_model import MFEMMesh, MeshFile
from petram.mfem_model import MFEM_ModelRoot
from petram.phys.em2da.em2da_model import EM2Da
from petram.phys.em2da.em2da_pec import EM2Da_PEC
from petram.phys.em2da.em2da_port import EM2Da_Port
from petram.phys.em2da.em2da_vac import EM2Da_Vac
from petram.phys.phys_const import epsilon0, mu0
from petram.sol.probe import load_probe
from petram.solver.parametric import Parametric
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU


INNER_RADIUS = .02
OUTER_RADIUS = .06
LENGTH = .055
FREQUENCY = 6.e9
CONDUCTIVITY = .015


def _reference_cutoffs(harmonic):
    # The two radial PEC boundary conditions give a singular 2x2 system.
    order = abs(harmonic)
    bracket = np.linspace(1.e-3, 300., 1001)

    def roots(bessel_j, bessel_y, count):
        def determinant(k):
            a, b = k*INNER_RADIUS, k*OUTER_RADIUS
            return bessel_j(order, a)*bessel_y(order, b) - bessel_y(order, a)*bessel_j(order, b)

        signs = np.signbit(determinant(bracket))
        changes = np.flatnonzero(signs[1:] != signs[:-1])
        return [brentq(determinant, bracket[i], bracket[i+1]) for i in changes[:count]]

    te1, te2 = roots(jvp, yvp, 2)
    tm1, = roots(jv, yv, 1)
    higher_modes = [te1, tm1, te2]
    return [0., *higher_modes] if harmonic == 0 else higher_modes


def _write_annulus(mfem, path):
    mesh = mfem.Mesh.MakeCartesian2D(12, 24, mfem.Element.QUADRILATERAL, True,
                                   OUTER_RADIUS - INNER_RADIUS, LENGTH)
    for index in range(mesh.GetNV()):
        mesh.GetVertexArray(index)[0] += INNER_RADIUS
    mesh.Print(str(path))
    apertures = {}
    for index in range(mesh.GetNBE()):
        axial = [mesh.GetVertexArray(v)[1] for v in mesh.GetBdrElementVertices(index)]
        for end in (0., LENGTH):
            if np.allclose(axial, end):
                apertures[end] = mesh.GetBdrAttribute(index)
    return apertures


def _coax_model(directory, apertures, harmonic, tem_only=False):
    model = MFEM_ModelRoot()
    model.root_path = model.model_path = str(directory)
    general = model['General']
    general.ns_name = 'global'
    general.ns_string = 'from petram.phys.common.rf_port_scanner import PortScan\n'
    mesh = model['Mesh'].add_node('Mesh1', MFEMMesh)
    mesh_file = mesh.add_node('MeshFile1', MeshFile)
    mesh_file.path = str(directory / 'coax.mesh')
    mesh_file.refine = 0
    physics = model['Phys'].add_node('EM2Da1', EM2Da)
    physics.freq_txt = str(FREQUENCY)
    physics.order_txt = '3'
    physics.coeffnorm_txt = str(mu0)
    material = physics['Domain'].add_node('Fill', EM2Da_Vac)
    material.sel_index_txt = '1'
    material.sigma_txt = str(CONDUCTIVITY)
    material.t_mode_txt = str(harmonic)
    boundary = physics['Boundary']
    boundary.add_node('Wall', EM2Da_PEC).sel_index_txt = 'remaining'

    modes = ['TEM'] if harmonic == 0 else []
    if not tem_only:
        modes.extend([f'TE({harmonic},1)', f'TM({harmonic},1)', f'TE({harmonic},2)'])
    ports = []
    for port_id, end in enumerate((0., LENGTH), 1):
        port = boundary.add_node(f'Port{port_id}', EM2Da_Port)
        port.port_idx = port_id
        port.sel_index_txt = str(apertures[end])
        port.sigma_txt = str(CONDUCTIVITY)
        port.t_mode_txt = str(harmonic)
        port.modemn = 'Coax(MM)'
        port.mode_settings[port.modemn] = {
            'retained': ' '.join(modes),
            'excitation': {mode: {'power': '0', 'phase': '0'} for mode in modes},
            'candidate_count': None,
        }
        ports.append(port)
    step = model['Solver'].add_node('Parametric1', Parametric)
    step.assembly_method = 1
    step.scanner = 'PortScan()'
    stationary = step.add_node('Stationary1', StdSolver)
    stationary.phys_model = 'EM2Da1'
    stationary.add_node('SuperLU1', SuperLU)
    return model, ports


def _check_result(directory, ports, harmonic, probe_name='probe_Smat'):
    _, columns = load_probe(str(directory / probe_name))
    matrix = columns.T
    kc = np.asarray(_reference_cutoffs(harmonic))[:len(ports[0].get_probes())]
    omega = 2*np.pi*FREQUENCY
    beta = np.sqrt(omega**2*mu0*(epsilon0 + 1j*CONDUCTIVITY/omega) - kc**2)
    count = len(kc)
    expected = np.zeros((2*count, 2*count), dtype=complex)
    expected[:count, count:] = expected[count:, :count] = np.diag(np.exp(1j*beta*LENGTH))
    assert matrix.shape == expected.shape
    np.testing.assert_allclose(matrix, expected, atol=1.e-6, rtol=0.)


@pytest.mark.parametrize(('harmonic', 'tem_only'), [(0, False), (-1, False), (0, True)])
def test_coax_port_modes(tmp_path, monkeypatch, harmonic, tem_only):
    import mfem.ser as mfem

    apertures = _write_annulus(mfem, tmp_path / 'coax.mesh')
    model, ports = _coax_model(tmp_path, apertures, harmonic, tem_only)
    model['General'].write_ns_script_data(dir=str(tmp_path))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('PETRAM_ARRAY_ID', '0')
    monkeypatch.setenv('PETRAM_ARRAY_COUNT', '1')
    engine = SerialEngine(model=model)
    solver, = engine.run_build_ns(dir=str(tmp_path))
    solver.run(engine, is_first=True)
    _check_result(tmp_path, ports, harmonic)
