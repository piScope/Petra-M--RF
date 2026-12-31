# RF tests

From the repository root, run the saved examples with:

```bash
python -m pytest -v
```

The default collection is `test_examples.py`. Pass means each saved example
completes geometry generation, meshing, and its solver sequence without an
exception or process failure. Logs and solutions are retained in a printed
temporary directory. This suite does not assert numerical accuracy.

The numerical regressions in `tests/regression/` use public examples to
check analytical agreement and convergence. Run them explicitly with

```bash
python -m pytest tests/regression/ -v
```

An explicit path overrides the default collection. Use `python -m pytest
tests/ -v` to collect both groups.

Low-level port and divergence constraint tests live in
`TwoPiTestKit/unit_tests/rf/`. The public tests run independently of TestKit.

Tests use RF from this checkout. To also use a sibling base checkout:

```bash
PYTHONPATH=../Petra-M/python python -m pytest -v
```
