"""
Regression checks for multiplier essential-boundary expressions.
"""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mfem.ser as mfem
import numpy as np

from petram.phys.phys_model import PhysModule
from petram.phys.em1d.em1d_div import EM1D_Div
from petram.phys.em3d.em3d_div import EM3D_Div


class ConstraintPhys(PhysModule):
    def get_fec_type(self, idx):
        return 'H1'


class DivEssentialTest(unittest.TestCase):
    cases = ((EM1D_Div, 1, 'line2vert', 3),
             (EM3D_Div, 3, 'vol2surf', 1))

    def make_constraint(self, cls, dim, key):
        root = ConstraintPhys()
        root.dim = dim
        div = cls()
        root['Div'] = div
        div._global_ns = {'chosen': [20], 'exterior_bdr': [-1]}
        div._sel_index = [1, 2]
        mesh = SimpleNamespace(extended_connectivity={
            key: {1: [10, 99], 2: [99, 20]}})
        engine = SimpleNamespace(get_mesh=lambda mm: mesh)
        div.preprocess_params(engine)
        return div, mesh, engine

    def test_defaults_and_field_indices(self):
        for cls, dim, key, psi_idx in self.cases:
            with self.subTest(cls=cls.__name__):
                div, mesh, engine = self.make_constraint(cls, dim, key)
                self.assertEqual(div.psi0_txt, '0.0')
                self.assertEqual(div.essential_bdr, 'exterior_bdr')
                self.assertEqual(div.get_essential_idx(psi_idx), [10, 20])
                for idx in range(psi_idx):
                    self.assertEqual(div.get_essential_idx(idx), [])

    def test_complex_boundary_panel(self):
        for cls, dim, key, psi_idx in self.cases:
            with self.subTest(cls=cls.__name__):
                div = cls()
                self.assertEqual(div.panel1_param()[0][1:3], ['0.0', 0])
                values = ('1+2j', '[]', 'div(E)=0')
                div.import_panel1_value(values)
                self.assertEqual(div.get_panel1_value(), values)
                with patch('wx.CallAfter') as call_after:
                    div.import_panel1_value(('invalid', '10', 'div(J)=0'))
                    call_after.assert_called_once()
                    self.assertIsNone(call_after.call_args.kwargs['parent'])
                    self.assertIn('ValueError',
                                  call_after.call_args.kwargs['traceback'])
                self.assertEqual(div.get_panel1_value(), values)

    def test_complex_boundary_projection(self):
        meshes = (mfem.Mesh.MakeCartesian1D(2, 1.),
                  mfem.Mesh.MakeCartesian3D(
                      2, 2, 2, mfem.Element.HEXAHEDRON, 1., 1., 1.))
        for (cls, dim, key, psi_idx), mesh in zip(self.cases, meshes):
            fec = mfem.H1_FECollection(1, dim)
            fes = mfem.FiniteElementSpace(mesh, fec)
            div = cls()
            div._sel_index = [1]
            div.essential_bdr = '[1, 2]'
            div._global_ns = {}
            div._essential_bdr_ns = {}
            engine = SimpleNamespace(get_mesh=lambda mm: mesh)
            marker = mfem.intArray([1, 1]+[0]*(mesh.bdr_attributes.Max()-2))
            essential = mfem.intArray()
            fes.GetEssentialTrueDofs(marker, essential)
            for text in ('1+2j', '0.0'):
                div.psi0_txt = text
                for real in (True, False):
                    with self.subTest(cls=cls.__name__, text=text, real=real):
                        gf = mfem.GridFunction(fes)
                        gf.Assign(7.)
                        div.apply_essential(engine, gf, real=real, kfes=psi_idx)
                        value = complex(text).real if real else complex(text).imag
                        expected = np.full(fes.GetVSize(), 7.)
                        expected[essential.ToList()] = value
                        np.testing.assert_allclose(gf.GetDataArray(), expected)
                        gf.Assign(7.)
                        div.apply_essential(engine, gf, real=real, kfes=0)
                        np.testing.assert_allclose(gf.GetDataArray(), 7.)

    def test_boundary_expressions(self):
        expressions = (('internal_bdr', [99]),
                       ('exterior_bdr + internal_bdr', [10, 20, 99]),
                       ('chosen', [20]),
                       ('10, 20', [10, 20]),
                       ('[10, 20]', [10, 20]),
                       ('(10,)', [10]),
                       ('10', [10]),
                       ('[]', []),
                       ('  ', []))
        for cls, dim, key, psi_idx in self.cases:
            div, mesh, engine = self.make_constraint(cls, dim, key)
            for expression, expected in expressions:
                with self.subTest(cls=cls.__name__, expression=expression):
                    div.essential_bdr = expression
                    self.assertEqual(div.get_essential_idx(psi_idx), expected)

    def test_selection_and_geometry_refresh(self):
        for cls, dim, key, psi_idx in self.cases:
            with self.subTest(cls=cls.__name__):
                div, mesh, engine = self.make_constraint(cls, dim, key)
                div._sel_index = [1]
                div.preprocess_params(engine)
                self.assertEqual(div.get_essential_idx(psi_idx), [10, 99])
                div.essential_bdr = 'internal_bdr'
                self.assertEqual(div.get_essential_idx(psi_idx), [])
                mesh.extended_connectivity[key][1] = [30, 99]
                div.essential_bdr = 'exterior_bdr'
                div.preprocess_params(engine)
                self.assertEqual(div.get_essential_idx(psi_idx), [30, 99])
                div._sel_index = []
                div.preprocess_params(engine)
                self.assertEqual(div.get_essential_idx(psi_idx), [])

    def test_invalid_expression_is_reported(self):
        for cls, dim, key, psi_idx in self.cases:
            with self.subTest(cls=cls.__name__):
                div, mesh, engine = self.make_constraint(cls, dim, key)
                div.essential_bdr = 'undefined_boundary_name'
                with self.assertRaises(NameError):
                    div.get_essential_idx(psi_idx)


if __name__ == '__main__':
    unittest.main()
