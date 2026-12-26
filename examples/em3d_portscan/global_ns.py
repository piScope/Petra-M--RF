from petram.helper.variables import variable, coefficient
from petram.phys.common.rf_port_scanner import PortScan

ph = 0.0
freq1 = 4.5e9

@coefficient.float()
def one():
    coeff1 = mfem.ConstantCoefficient(1.0)
    return coeff1