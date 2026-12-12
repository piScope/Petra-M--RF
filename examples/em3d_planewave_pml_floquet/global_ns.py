from numpy import pi
from petram.phys.phys_const import c as c1
import os

order=2
freq1 = 1e9
omega1 = 2*pi*freq1

eps2 = float(os.environ.get("EPS2", "1.0"))
mu2 = float(os.environ.get("MU2", "1.0"))

n1y = 0.1
n1z = 0.3

k1y = n1y*omega1/c1
k1z = n1z*omega1/c1