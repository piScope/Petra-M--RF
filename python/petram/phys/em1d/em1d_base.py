import traceback
import numpy as np

from petram.model import Domain, Bdry, Pair
from petram.phys.phys_model import Phys, PhysModule, VectorPhysCoefficient, PhysCoefficient
from petram.phys.pycomplex_coefficient import PyComplexConstant

# define variable for this BC.
from petram.phys.vtable import VtableElement, Vtable
data =  (('Einit', VtableElement('Einit', type='float',
                                  guilabel = 'E(init)',
                                  suffix =('r', 'phi', 'z'),
                                  default = np.array([0,0,0]), 
                                  tip = "initial_E",
                                  chkbox = True)),)
class Einit_p(VectorPhysCoefficient):
   def EvalValue(self, x):
       v = super(Einit_p, self).EvalValue(x)
       v = np.array((v[0], v[2]))
       if self.real:  val = v.real
       else: val =  v.imag
       return val
class rEinit_t(PhysCoefficient):
   def EvalValue(self, x):
       v = super(rEinit_t, self).EvalValue(x)
       v = v[1]*x[0]
       if self.real:  val = v.real
       else: val =  v.imag
       return val
    

class EM1D_Domain(Domain, Phys):
    has_3rd_panel = True    
    vt3  = Vtable(data)   
    def __init__(self, **kwargs):
        super(EM1D_Domain, self).__init__(**kwargs)
        Phys.__init__(self)
        
    def attribute_set(self, v):
        super(EM1D_Domain, self).attribute_set(v)
        v['sel_readonly'] = False
        v['sel_index'] = []
        return v
    
    def get_init_coeff(self, engine, real=True, kfes=0):
        if kfes > 2: return
        if not self.use_Einit: return
        
        f_name = self.vt3.make_value_or_expression(self)
        if kfes == 0:
            coeff = Einit_p(2, f_name[0],
                       self.get_root_phys().ind_vars,
                       self._local_ns, self._global_ns,
                       real = real)
            return self.restrict_coeff(coeff, engine, vec = True)            
        else:
            coeff = rEinit_t(f_name[0],
                       self.get_root_phys().ind_vars,
                       self._local_ns, self._global_ns,
                       real = real)
            return self.restrict_coeff(coeff, engine)                        

    def get_coeffs(self):
        """
        Return full epsilon, mu, sigma coefficients and ky, kz before PML.

        Epsilon and sigma include the Maxwell frequency and row scaling.
        Mu includes reciprocal row scaling, so its inverse matches the
        curl coefficient. Coefficients may be complex scalars or tensors.
        """
        raise NotImplementedError("get_coeffs should be implemented by the material domain")

    def get_div_coeffs_cmpt(self, j):
        """
        Return Q[0, j], Q[1, j], Q[2, j], ky, kz for divergence assembly.
        """
        ec, mc, sc, ky, kz = self.jited_coeff
        # TODO: apply the PML transformation to ec, mc, sc together here,
        # before forming Q and extracting its components.
        q = ec + sc
        if q.kind == 'matrix':
            return q[0, j], q[1, j], q[2, j], ky, kz
        column = [PyComplexConstant(0.0) for i in range(3)]
        column[j] = q
        return column[0], column[1], column[2], ky, kz

class EM1D_Bdry(Bdry, Phys):
    has_3rd_panel = True        
    vt3  = Vtable(data)   
    def __init__(self, **kwargs):
        super(EM1D_Bdry, self).__init__(**kwargs)
        Phys.__init__(self)
        
    def attribute_set(self, v):
        super(EM1D_Bdry, self).attribute_set(v)
        v['sel_readonly'] = False
        v['sel_index'] = []
        return v

    def get_init_coeff(self, engine, real=True, kfes=0):
        if kfes > 2: return
        if not self.use_Einit: return
        
        f_name = self.vt3.make_value_or_expression(self)
        if kfes == 0:
            coeff = Einit_p(2, f_name[0],
                       self.get_root_phys().ind_vars,
                       self._local_ns, self._global_ns,
                       real = real)
            return self.restrict_coeff(coeff, engine, vec = True)            
        else:
            coeff = rEinit_t(f_name[0],
                       self.get_root_phys().ind_vars,
                       self._local_ns, self._global_ns,
                       real = real)
            return self.restrict_coeff(coeff, engine)                                    


     

