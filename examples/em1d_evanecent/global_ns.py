from numpy import pi
from petram.phys.phys_const import c as c1

freq1 = 0.1e9
omega1 = 2*pi*freq1

ny = 1.05
nz = 0.1

k1y = ny*omega1/c1
k1z = nz*omega1/c1