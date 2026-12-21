from pathlib import Path
import runpy
import numpy as np
from petram import mfem_config


def test_incident_aperture_samples(monkeypatch):
    monkeypatch.setattr(mfem_config, "use_parallel", False)
    import mfem.ser as mfem
    from petram.phys.common.rf_portmodes.mode_catalog import analyze_portmodes
    from petram.phys.em3d.em3d_port_preview import sample_incident_fields

    root = Path(__file__).resolve().parents[2]
    model = runpy.run_path(str(root/'examples/coax/model.py'))['make_model']()
    phys = model['Phys']['EM3D1']
    phys.freq_txt = '5e9'
    port = phys['Boundary']['Port1']
    port.mode = 'Rect(MM)'
    port._global_ns = {}
    phys._global_ns = {}
    port.sel_index_txt = '1'
    port.mode_settings[port.mode] = {
        'retained': 'TE(1,0) TE(2,0) TE(3,0)',
        'excitation': {'TE(1,0)': {'power': '1', 'phase': '0'},
                       'TE(2,0)': {'power': '.49', 'phase': '90'},
                       'TE(3,0)': {'power': '.25', 'phase': '30'}},
        'candidate_count': None,
    }
    mesh = mfem.Mesh.MakeCartesian3D(2, 2, 2, mfem.Element.HEXAHEDRON, .08, .04, .12)
    points, triangles, modes = sample_incident_fields(port, mesh, 4)
    assert points.shape == (100, 3) and triangles.shape == (128, 3)
    assert np.allclose(points[:, 2], 0)
    assert np.ptp(points[:, 0]) > 0 and np.ptp(points[:, 1]) > 0
    np.testing.assert_allclose([power for _, _, power in modes], (1, .49, 0))
    for i, (_, e, _) in enumerate(modes, 1):
        np.testing.assert_allclose(e[:, 0], 0, atol=1e-12)
        basis = np.sin(np.pi*i*points[:, 0]/.08)
        reference = e[np.argmax(np.abs(basis)), 1]/basis[np.argmax(np.abs(basis))]*basis
        np.testing.assert_allclose(e[:, 1], reference, atol=1e-10)
    np.testing.assert_allclose(modes[1][1].real, 0, atol=1e-10)

    _, _, candidates = analyze_portmodes(port, mesh)
    np.testing.assert_allclose([mode.forward_fraction for mode in candidates], (1, 1, 0))
    port.sigma_txt = '.01'
    _, _, candidates = analyze_portmodes(port, mesh)
    assert not candidates[2].propagating
    beta = candidates[2].beta
    np.testing.assert_allclose(candidates[2].forward_fraction, beta.real/abs(beta))
    assert 0 < candidates[2].forward_fraction < 1


def test_cylindrical_preview_directions():
    from petram.phys.common.rf_portmodes.common import PortGeometry
    from petram.phys.em3d.em3d_port_preview import _cylindrical_directions

    geometry = PortGeometry(kind='circular', ctr=np.array([2., 3., 4.]),
                            ax1=np.array([0., 1., 0.]), ax2=np.array([1., 0., 0.]),
                            norm=np.array([0., 0., -1.]), a=1.)
    points = geometry.ctr + np.array([geometry.ax1, geometry.ax2,
                                      -geometry.ax1, -geometry.ax2, np.zeros(3)])
    cosine, sine = _cylindrical_directions(points, geometry)
    np.testing.assert_allclose(cosine, [1., 0., -1., 0., 1.])
    np.testing.assert_allclose(sine, [0., 1., 0., -1., 0.])
