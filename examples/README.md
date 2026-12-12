# RF examples

This directory contains EM1D and EM3D simulation models.

See the [modeling guide](MODELING_GUIDE.md) for setup details and analytical checks.

- [coax](coax/): Coax port boundary conditions. 10 MHz reference simulation without a divergence constraint.
- [coax_divfree](coax_divfree/): The coax model using a low frequency (10 kHz).`div(J)=0` constraint and zero multiplier on `exterior_bdr`. Note port H-field integration order is elevated to `(a,b)=(2,4)`.
- [coax_divfree_1KHz](coax_divfree_1KHz/): 1 kHz version of the coax model. It uses (a,b)=(2,6)` on both ports to reduce low-frequency integration error.
- [em1d_planewave](em1d_planewave/): 1 GHz oblique plane wave in uniform vacuum, with nonzero ky and kz, testing the coupled port polarizations.
- [em1d_dielectric_interface](em1d_dielectric_interface/): 1 GHz oblique plane wave crossing a relative-permittivity jump from 1 to 4, with relative permeability fixed at 1.
- [em1d_magnetic_interface](em1d_magnetic_interface/): 1 GHz oblique plane wave crossing a permeability jump from 1 to 4, with relative permittivity fixed at 1.
