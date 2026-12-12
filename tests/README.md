# RF tests

From the repository root, run the saved examples with:

```bash
python -m pytest -v
```

The default collection is `test_examples.py`. Pass means each saved example
completes geometry generation, meshing, and its solver sequence without an
exception or process failure. Logs and solutions are retained in a printed
temporary directory. This suite does not assert numerical accuracy.

The test groups are:

- `test_examples.py`: run every `examples/*/model.py` as saved.
- `regression`: runs tests to check numerical accuracy.
- `others/`: smaller assembly, port, boundary-condition, and interface tests.

Run the analytical regressions or smaller tests explicitly:

```bash
python -m pytest tests/regression/ -v
python -m pytest tests/others/ -v
```

An explicit path overrides the default collection. Use `python -m pytest
tests/ -v` to collect all implemented groups.

Tests use RF from this checkout. To also use a sibling base checkout:

```bash
PYTHONPATH=../Petra-M/python python -m pytest -v
```
