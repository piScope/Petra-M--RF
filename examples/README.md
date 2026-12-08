# RF examples

This directory contains various EM3D models simulations

- [coax](coax/): Coax port boundary conditions. 10 MHz reference simulation without a divergence constraint.
- [coax_divfree](coax_divfree/): The coax model using a low frequency (10 kHz).`div(J)=0` constraint and zero multiplier on `exterior_bdr`. Note port H-field integration order is elevated to `(a,b)=(2,4)`.
- [coax_divfree_1KHz](coax_divfree_1KHz/): 1 kHz version of the coax model. It uses (a,b)=(2,6)` on both ports to reduce low-frequency integration error.
