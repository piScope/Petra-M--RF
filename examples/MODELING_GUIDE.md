# Modeling guide for RF examples

The [example index](README.md) lists models to use as starting points. The
notes below explain each example's purpose, physical setup, adaptation
points, and expected solution. General physics interfaces and divergence
constraint settings are described in the Petra-M manual.

## em3d_coax: 10 MHz TEM reference

Use [em3d_coax](em3d_coax/) as the unconstrained EM3D coaxial reference. Its annular
cross-section has inner radius 0.05 m and outer radius 0.15 m, extruded along
z. It uses polynomial order 2, `Coax(TEM)` ports on boundaries 6 and 7,
and PEC on the remaining boundaries. Port1 is excited and Port2 has zero
incoming amplitude. The material is vacuum and `Div1` is disabled.

The TEM electric field is radial with a 1/r transverse profile. Compare
complex fields, including phase; a real-part-only plot at one phase can
hide or exaggerate differences. For a full analytical comparison, include
the longitudinal propagation phase and the port amplitude normalization.

When changing dimensions, regenerate geometry and mesh and recheck the port
and conductor selections. Match each port material to its adjacent domain.

## em3d_coax_divfree: 10 kHz constrained TEM

Use [em3d_coax_divfree](em3d_coax_divfree/) for the same coaxial geometry at 10 kHz.
`Div1` enforces `div(J)=0` throughout the domain. The finite-element order
remains 2.

Both ports use `(intorder_a,intorder_b)=(2,4)` for the port H-field integration.
Accurate port integration matters at low frequency: excitation error can
obscure the expected TEM field. These parameters control quadrature, not
finite-element polynomial order. Keep both ports consistent and test
quadrature convergence after changing frequency or mesh.

## em3d_coax_divfree_1KHz: lower-frequency constrained TEM

Use [em3d_coax_divfree_1KHz](em3d_coax_divfree_1KHz/) for the 1 kHz version. Geometry,
materials, PEC conditions, and divergence constraint follow the 10 kHz case.
Both ports use `(intorder_a,intorder_b)=(2,6)` to obtain an accurate TEM
field at this frequency.

The 10 kHz and 1 kHz quadrature settings are example choices, not
universal prescriptions for arbitrary meshes or frequencies. Compare their
radial field profiles with the TEM reference while accounting for frequency,
phase, and excitation normalization.

## em1d_planewave: oblique vacuum propagation

Use [em1d_planewave](em1d_planewave/) to check propagation, port polarization
coupling, and whether a constraint preserves an already divergence-free field.
The example uses 1 GHz, `ny=0.1`, `nz=0.3`, 100 elements, and length
`3*3e8/freq1` (0.9 m at the saved frequency). Port1 excites unit Ey; Port2
has no incoming wave.

In `global_ns.py`, `ny` and `nz` set `ky=ny*omega/c` and `kz=nz*omega/c`.
When changing these parameters, keep the material and both ports consistent.
If the propagation medium changes, update the port material parameters too.

For propagation along positive x, the vacuum analytical solution is

```text
k0 = omega*sqrt(epsilon0*mu0)
beta = sqrt(k0**2 - ky**2 - kz**2)
E(x) = (-(ky*Ay + kz*Az)/beta, Ay, Az) * exp(i*beta*x).
```

Ay and Az include the incident port phase. For the saved Ey excitation,
Ez and reflection should vanish up to discretization and numerical error.
Constraint off, `div(J)=0`, and `div(E)=0` should approach the same solution.
Both transverse wave numbers are nonzero, exercising the port's magnetic
cross-polarization coupling.

Changing frequency with the saved length expression preserves electrical
length. For a fixed-geometry low-frequency study, replace that expression
with a constant.

## em1d_dielectric_interface: polarization charge

Use [em1d_dielectric_interface](em1d_dielectric_interface/) to test material
weighting and the physical jump in normal E. The active mesh is `Mesh1D1`:
two 0.5 m segments with 100 elements each. Frequency is 1 GHz, `ny=0.5`, and
`nz=0`. The left material has `(epsilon_r,mu_r)=(1,1)` and the right `(4,1)`.
Port1 excites unit Ey, giving TM polarization with Ex, Ey, and Hz nonzero.
Here `ny` sets `ky=ny*omega/c`; both materials and ports use this common ky.

At x=0.5 m, Ey and Hz are continuous and

```text
epsilon_left*Ex_left = epsilon_right*Ex_right.
```

Thus the right Ex trace is one quarter of the left trace. Constraint off
and `div(J)=0` should reproduce the same reflection/transmission solution.
Literal `div(E)=0` is a different physical condition here and should not be
used as an equivalent-solution regression case.

Domain attributes 1 and 2 select the left and right materials. The node
`Vac2` selects the left material and `Vac1` selects the right: use selections,
not name suffixes, to identify them. Ports select exterior boundaries 1 and
3, with the right port's relative permittivity set to 4. Recheck attributes
after changing geometry or mesh construction.

The active mesh has fixed segment lengths; the alternative frequency-scaled
mesh is disabled. When changing material contrast, update the adjacent port
too and retain the common ky in both materials and both ports. Retain the
discontinuous space for Ex so that it can represent the physical jump.
The analytical reflection/transmission reference is given
[below](#analytical-check-for-the-interface-examples).

## em1d_magnetic_interface: continuous normal E

Use [em1d_magnetic_interface](em1d_magnetic_interface/) to test both constraint
modes in a scattering problem without polarization surface charge. Mesh,
frequency, transverse wave numbers, and excitation match the dielectric
example, but the materials are `(epsilon_r,mu_r)=(1,1)` on the left and
`(1,4)` on the right.

Ex is continuous at the interface because epsilon is constant. Off,
`div(J)=0`, and `div(E)=0` should approach the same solution. The wavelength
is shorter on the right, and reflection is nonzero.

The active mesh is `Mesh1D1`, with two 0.5 m segments and 100 elements per
material. Domain attributes 1 and 2 select the left and right materials;
ports select boundaries 1 and 3. The right port uses relative permittivity
1 and relative permeability 4. When adapting the permeability contrast,
update that port to match and keep ky common to both materials and ports.

### Analytical check for the interface examples

Use absolute epsilon and mu and the common ky. For these lossless,
propagating TM waves, define positive real longitudinal wave numbers and
the tangential admittances:

```text
beta_j = sqrt(omega**2*epsilon_j*mu_j - ky**2)
Y_j = omega*epsilon_j/beta_j
r = (Y_1 - Y_2)/(Y_1 + Y_2)
t = 1 + r.
```

r and t refer to tangential Ey at the interface. For unit Ey incident at
x=0 and interface x=a:

```text
Left:
  F = exp(i*beta_1*x)
  R = r*exp(2*i*beta_1*a)*exp(-i*beta_1*x)
  Ey = F + R
  Ex = -(ky/beta_1)*F + (ky/beta_1)*R
Right:
  Ey = t*exp(i*beta_1*a)*exp(i*beta_2*(x-a))
  Ex = -(ky/beta_2)*Ey
Ez = 0.
```

At the saved settings, r is approximately -0.28285965 for the dielectric
interface and +0.38196601 for the magnetic interface. These signs refer to
Ey, not the total electric-field magnitude or reflected power.
