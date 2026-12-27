from numpy import exp, pi, sqrt
from scipy.constants import epsilon_0, mu_0
from scipy.special import j1, jnp_zeros, jvp

radius = 0.01
length = 0.20
frequency = 10e9
sigma0 = 0.05
harmonic = 1  # use +1 or -1
field_order = 2
nr0 = 12
nz0 = 120

omega1 = 2 * pi * frequency
kc = jnp_zeros(1, 1)[0] / radius
beta = sqrt(omega1**2 * mu_0 * (epsilon_0 + 1j * sigma0 / omega1) - kc**2)
reflection = -exp(2j * beta * length)


def er_profile(r):
    """TE11 radial electric profile with unit axial-center amplitude."""
    x = kc * r
    return 2 * j1(x) / x if x != 0 else 1.0


def ephi_profile(r):
    """TE11 azimuthal electric profile for the signed harmonic."""
    return 2j * harmonic * jvp(1, kc * r)


# F(z) = exp(i beta z) + reflection * exp(-i beta z).
# The input H_t is F'(0)/(i omega mu_0) times (z_hat cross E_t).
drive_factor = beta * (1 - reflection) / (omega1 * mu_0)
