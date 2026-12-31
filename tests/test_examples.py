"""
Run every saved example in an isolated process.

"""
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest


REPOSITORY = Path(__file__).resolve().parents[1]
EXAMPLES = REPOSITORY / 'examples'


def solve_example():
    """
    Load and solve the copied model in the worker's current directory.
    """
    import petram.mfem_config as mfem_config
    mfem_config.use_parallel = False
    os.environ['PETRAM_ARRAY_ID'] = '0'
    os.environ['PETRAM_ARRAY_COUNT'] = '1'

    # Import serial MFEM before modules that could initialize parallel MFEM.
    import mfem.ser
    import petram.debug as debug
    from petram.engine import SerialEngine
    from petram.mesh.gmsh_mesh_model import GmshMesh

    debug.set_debug_level(0)
    namespace = runpy.run_path('model.py', run_name='example_model')
    model = namespace['make_model']()
    model.root_path = os.getcwd()
    model.model_path = os.getcwd()
    engine = SerialEngine(model=model)
    solvers = engine.run_build_ns(dir=os.getcwd())
    assert solvers, 'The saved model has no active solvers'

    # Exported models may refer to geometry/mesh assets from a GUI session.
    # Rebuild those assets locally instead of reading the author's cache.
    for geometry in model['Geometry'].values():
        if geometry.enabled:
            engine.run_geom_gen(geometry)
            engine.end_geom_gen(geometry)
    for mesh in model['Mesh'].values():
        if mesh.enabled and isinstance(mesh, GmshMesh):
            engine.run_mesh_gen(mesh)

    for index, solver in enumerate(solvers):
        solver.run(engine, is_first=index == 0)

    Path('result.json').write_text(json.dumps({'completed': True}, indent=2))
    print('EXAMPLE PASSED', Path.cwd().name, flush=True)


class ExampleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        location = os.environ.get('PETRAM_EXAMPLE_OUTPUT')
        if location:
            Path(location).mkdir(parents=True, exist_ok=True)
        cls.output = Path(tempfile.mkdtemp(
            prefix='petram_rf_examples_', dir=location))
        for name in ('mesh', 'cad'):
            source = REPOSITORY / name
            if source.is_dir():
                shutil.copytree(source, cls.output / name)
        print(f'\nExample logs and solutions: {cls.output}', flush=True)

    def run_example(self, source):
        """
        Run a saved example without sharing native solver state with others.
        """
        work = self.output / source.relative_to(REPOSITORY)
        shutil.copytree(source, work)
        environment = os.environ.copy()
        # PYTHONPATH entries must still refer to the same checkouts after cwd
        # changes to the copied example. Always test this RF source tree.
        paths = [str(REPOSITORY / 'python')]
        paths.extend(str(Path(p).resolve()) for p in
                     environment.get('PYTHONPATH', '').split(os.pathsep) if p)
        environment['PYTHONPATH'] = os.pathsep.join(paths)
        log = work / 'run.log'
        with log.open('w') as stream:
            try:
                completed = subprocess.run(
                    [sys.executable, str(Path(__file__).resolve()), '--worker'],
                    cwd=work, env=environment, stdout=stream,
                    stderr=subprocess.STDOUT, timeout=900)
            except subprocess.TimeoutExpired:
                self.fail(f'{source.name} exceeded 900 seconds; see {log}')
        self.assertEqual(completed.returncode, 0,
                         f'{source.name} failed; see {log}\n' +
                         log.read_text()[-6000:])
        self.assertTrue((work / 'result.json').is_file(),
                        f'{source.name} did not finish its solver sequence; see {log}')


def example_test(source):
    """
    Give each discovered example its own unittest result.
    """
    def test(self):
        self.run_example(source)
    test.__doc__ = f'Build and solve examples/{source.name} as saved.'
    return test


for model_file in sorted(EXAMPLES.glob('*/model.py')):
    setattr(ExampleTests, 'test_' + model_file.parent.name,
            example_test(model_file.parent))


if __name__ == '__main__':
    if sys.argv[1:] == ['--worker']:
        solve_example()
    else:
        unittest.main()
