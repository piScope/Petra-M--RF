# Analytical regression tests

This directory checks physical solutions against analytical references,
separately from saved-example execution and small assembly tests. Run from
the repository root:

```bash
python -m pytest tests/regression/test_em1d_div.py -v
```

`test_em1d_div.py` uses the saved EM1D examples with these in-memory choices:

| Example | Constraint choices |
| --- | --- |
| `em1d_planewave` | Off, `div(J)=0`, `div(E)=0` |
| `em1d_dielectric_interface` | Off, `div(J)=0` |
| `em1d_magnetic_interface` | Off, `div(J)=0`, `div(E)=0` |

Independent traveling-wave and reflection/transmission formulas check the
complex fields and fitted wave amplitudes. Interface cases also check
normal-displacement continuity. Each choice runs at the saved mesh count
and twice that count, with error bounds and a convergence check. A secondary
check compares constrained solutions with their unconstrained reference.
`div(E)=0` is excluded at the dielectric interface because normal E jumps.

The 13 tests share 16 serial subprocess solves. Source examples are copied
and remain unchanged. Add `-s` to print the temporary artifact directory,
which contains logs, sampled complex fields, and error metrics. To use a
sibling Petra-M base checkout, prefix the command with
`PYTHONPATH=../Petra-M/python`.

`test_em3d_div.py` checks the PML/Floquet example in vacuum and with dielectric
or magnetic interfaces, with the constraint off and `div(J)=0` enabled.
It runs on two MPI ranks with MUMPS:

```bash
python -m pytest tests/regression/test_em3d_div.py -v
```

These tests cover isotropic, lossless physical media and full-domain
constraints. EM1D runs serially; EM3D includes PML and periodic-boundary checks.
Partial constraints and plasma response are outside their scope.
Default pytest still runs only `tests/test_examples.py`.
