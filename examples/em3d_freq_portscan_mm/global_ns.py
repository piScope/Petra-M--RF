from petram.helper.variables import variable, coefficient
from petram.phys.common.rf_port_scanner import PortScan

ph = 0.0
if "freq1" not in globals():
   freq1 = 1.0

@coefficient.float()
def one():
    coeff1 = mfem.ConstantCoefficient(1.0)
    return coeff1