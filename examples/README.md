# RF examples

See the [modeling guide](MODELING_GUIDE.md) for setup details and analytical checks.

- [em1d_dielectric_interface](em1d_dielectric_interface/) — Oblique plane-wave reflection and transmission at a permittivity jump.
- [em1d_evanecent](em1d_evanecent/) — Evanescent plane-wave decay in vacuum at 100 MHz.
- [em1d_magnetic_interface](em1d_magnetic_interface/) — Oblique plane-wave reflection and transmission at a permeability jump.
- [em1d_planewave](em1d_planewave/) — Oblique plane-wave propagation in vacuum with coupled port polarizations.
- [em2d_portscan](em2d_portscan/) — Lossy parallel-plate PortScan at nonzero `kz` with propagating-channel output.
- [em2d_portscan_floquet](em2d_portscan_floquet/) — Lossy EM2D PortScan with translated Floquet sides, a 26° phase shift, and signed Fourier orders.
- [em2da_circular_port](em2da_circular_port/) — Lossy 10 GHz circular guide with two EM2Da multimode ports.
- [em2da_circular_wg](em2da_circular_wg/) — Lossy 10 GHz circular guide with a signed TE₁₁ magnetic drive, an axis condition, and a PEC cap.
- [em3d_circular_wg](em3d_circular_wg/) — 3D reference for the lossy circular guide, with a TE₁₁ port and PEC cap.
- [em3d_coax](em3d_coax/) — 10 MHz EM3D coaxial TEM reference.
- [em3d_coax_divfree](em3d_coax_divfree/) — 10 kHz coaxial TEM with a `div(J)=0` constraint.
- [em3d_coax_divfree_1KHz](em3d_coax_divfree_1KHz/) — 1 kHz coaxial TEM with `div(J)=0` and higher port quadrature order.
- [em3d_freq_portscan_mm](em3d_freq_portscan_mm/) — Frequency sweep of the multimode S-matrix of a straight rectangular guide.
- [em3d_freq_portscan_mm2](em3d_freq_portscan_mm2/) — Multimode S-parameters and mode conversion in a stepped rectangular guide.
- [em3d_planewave_pml_floquet](em3d_planewave_pml_floquet/) — Oblique plane-wave propagation with Floquet boundaries and a PML.
- [em3d_portarray](em3d_portarray/) — S-parameter scan using 3D port arrays at 5 GHz.
- [em3d_portload_mm](em3d_portload_mm/) — Coupled coaxial ports driven through a multimode PortLoad S-matrix.
- [em3d_portscan](em3d_portscan/) — Fixed-frequency TE₁₀ S-parameter scan of a straight rectangular guide.
