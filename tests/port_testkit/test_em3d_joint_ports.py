"""
Exercise the named EM3D modal equations through the serial solver.
"""
from pathlib import Path
import runpy
import shutil

import numpy as np
import pytest


@pytest.mark.parametrize('drive, fixed', [
    ((1, 0), False), ((0, .7j), False), ((1, .7j), False),
    ((.6+.5j, 0), True),
])
def test_rectangular_guide(tmp_path, monkeypatch, drive, fixed):
    import petram.mfem_config as config

    monkeypatch.setattr(config, 'use_parallel', False)
    monkeypatch.setenv('PETRAM_ARRAY_ID', '0')
    monkeypatch.setenv('PETRAM_ARRAY_COUNT', '1')
    monkeypatch.chdir(tmp_path)

    import mfem.ser as mfem
    from petram.engine import SerialEngine
    from petram.phys.phys_const import epsilon0, mu0

    # Reuse the public example's model tree with a native Cartesian mesh.
    example = Path(__file__).resolve().parents[2] / 'examples/coax/model.py'
    for filename in ('global_ns.py', 'global_ns.dat'):
        shutil.copyfile(example.with_name(filename), tmp_path / filename)
    model = runpy.run_path(str(example))['make_model']()
    model.root_path = model.model_path = str(tmp_path)
    model['Geometry']['OCCSequence1'].enabled = False
    model['Mesh']['GmshMesh1'].enabled = False
    mesh_file = model['Mesh']['MeshGroup1']['MeshFile1']
    mesh_file.path = str(tmp_path / 'guide.mesh')
    mesh_file.refine = 1

    a, b, length = .08, .04, .12
    mesh = mfem.Mesh.MakeCartesian3D(8, 4, 12, mfem.Element.HEXAHEDRON, a, b, length)
    for i in range(mesh.GetNV()):
        vertex = mesh.GetVertexArray(i)
        x = vertex[0]/a
        vertex[0] += .4*a*x*(1-x)
    mesh.Print(mesh_file.path)
    end_attributes = {}
    for i in range(mesh.GetNBE()):
        element = mesh.GetBdrElement(i)
        z = [mesh.GetVertexArray(j)[2] for j in element.GetVerticesArray()]
        for end in (0., length):
            if np.allclose(z, end):
                end_attributes[end] = element.GetAttribute()

    phys = model['Phys']['EM3D1']
    frequency = 5e9
    phys.freq_txt = str(frequency)
    labels = ('TE(1,0)', 'TE(2,0)', 'TE(3,0)')
    names = []
    for i, end in enumerate((0., length), 1):
        port = phys['Boundary'][f'Port{i}']
        port.mode = 'Rect(MM)'
        port.sel_index_txt = str(end_attributes[end])
        if i == 1 and fixed:
            port.mode = 'Rect(TE10)'
            port.fixed_total_field = True
            port.inc_amp_txt = str(abs(drive[0])**2)
            port.inc_phase_txt = str(float(np.rad2deg(np.angle(drive[0]))))
            names.append(port.get_probes())
            continue
        amplitudes = (*drive, 0) if i == 1 else (0, 0, 0)
        port.mode_settings[port.mode] = {
            'retained': ' '.join(labels),
            'excitation': {
                label: {'power': str(abs(amplitude)**2),
                        'phase': str(float(np.rad2deg(np.angle(amplitude))))}
                for label, amplitude in zip(labels, amplitudes)
            },
        }
        names.append(port.get_probes())

    expected_names = [[f'E_port_{i}_TE_{m}_0' for m in (1, 2, 3)] for i in (1, 2)]
    if fixed:
        expected_names[0] = []
    assert names == expected_names
    engine = SerialEngine(model=model)
    (solver,) = engine.run_build_ns(dir=str(tmp_path))
    solver.run(engine, is_first=True)

    outgoing = [
        [complex(np.asarray(engine.sol_extra[name][name]).item()) for name in end_names]
        for end_names in names
    ]
    beta = np.sqrt((2*np.pi*frequency)**2 * epsilon0*mu0 -
                   (np.pi*np.arange(1, 3)/a)**2)
    np.testing.assert_allclose(outgoing[0], 0, atol=.025)
    np.testing.assert_allclose(outgoing[1][2], 0, atol=.025)
    # The local long axes agree and the outward normals are opposite, so
    # the rectangular TE electric traces have opposite signs at the ends.
    np.testing.assert_allclose(outgoing[1][:2],
                               -np.asarray(drive)*np.exp(1j*beta*length), atol=.025)

    if fixed:
        port = phys['Boundary']['Port1']
        assert not port.has_lf_contribution(0)
        assert not port.has_extra_DoF(0)
        assert port.get_essential_idx(0) == [end_attributes[0.]]

    if all(drive):
        port = phys['Boundary']['Port1']
        fes = engine.get_fes(phys, 0)
        restriction = port.get_restriction_array(engine)
        traces = []
        rows = []
        for i in range(len(labels)):
            electric = port.restrict_coeff(port._electric_coefficient(True, i), engine, vec=True)
            trace = engine.new_gf(fes)
            trace.Assign(0.)
            trace.ProjectBdrCoefficientTangent(electric, restriction)
            traces.append(engine.x2X(trace).GetDataArray().copy())
            lf = engine.new_lf(fes)
            lf.AddBoundaryIntegrator(mfem.VectorFEDomainLFIntegrator(electric))
            lf.Assemble()
            rows.append(engine.b2B(lf).GetDataArray().copy())
        traces = np.asarray(traces).T
        gram = rows @ traces
        assert abs(gram[0, 1]) > 1e-7*abs(gram[0, 0])
        np.testing.assert_allclose(port._projection_rows @ traces, np.eye(len(labels)), atol=1e-12)
