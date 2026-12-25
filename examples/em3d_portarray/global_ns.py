from petram.helper.variables import variable, coefficient
from petram.phys.common.rf_port_scanner import PortScan

ph = 0.0

@variable.float()
def test(x, y, z):
    return 0.02

@coefficient.float()
def one():
    coeff1 = mfem.ConstantCoefficient(1.0)
    return coeff1