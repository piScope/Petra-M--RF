'''
   divergence = 0 constraint

   this constraints add weak term, (grad u,  epsilon E), to the weak formulation.
   u is Lagurange multiplier, and descritized by H1 element.  

'''
import numpy as np
from scipy.sparse import csr_matrix, coo_matrix, lil_matrix, csc_matrix


from petram.model import Domain, Bdry, Pair
from petram.phys.phys_model  import Phys, VectorPhysCoefficient
from petram.phys.pycomplex_coefficient import PyComplexConstant
import numpy as np

import petram.debug as debug
#from petram.helper.chypre_to_pymatrix import *
dprint1, dprint2, dprint3 = debug.init_dprints('EM1D_Div')

from petram.mfem_config import use_parallel
if use_parallel:
   import mfem.par as mfem
   from mpi4py import MPI
   num_proc = MPI.COMM_WORLD.size
   myid     = MPI.COMM_WORLD.rank
else:
   import mfem.ser as mfem

#from mfem.common.sparse_utils import eliminate_rows, eliminate_cols , sparsemat_to_scipycsr
class Arctan(mfem.PyCoefficient):
   def EvalValue(self, x):
       return  np.arctan2(x[0], x[2])

def domain_constraints():
   return [EM1D_Div]

material_weighting_opts = ("div(J)=0", "div(E)=0")

class EM1D_Div(Domain, Phys):
    is_secondary_condition = True   
    has_essential = True
    def __init__(self, **kwargs):
        super(EM1D_Div, self).__init__(**kwargs)
        Phys.__init__(self)
        
    def attribute_set(self, v):
        super(EM1D_Div, self).attribute_set(v)
        v['sel_readonly'] = False
        v['sel_index'] = ['all']
        v['psi0_txt'] = "0.0"
        v['material_weighting'] = 0
        v['essential_bdr'] = 'exterior_bdr'
        return v
    
    def panel1_param(self):
        return [["psi",  self.psi0_txt,  0, {}],
                ["essential_bdr",  self.essential_bdr,  0, {}],
                [None, None, 1, {"values": material_weighting_opts}]]

    def panel1_tip(self):
        return ["Boundary value of psi for essentail BC",
                "Boundaryis where essential BC is imposed",
                "Enforce total-current conservation, including displacement current: div(ε_eff E)=0"]
                
    def get_panel1_value(self):
        return (self.psi0_txt,
                self.essential_bdr,
                material_weighting_opts[self.material_weighting])


    def import_panel1_value(self, v):

        try:
           _ = complex(v[0])
        except ValueError:
           import ifigure.widgets.dialog as dialog
           import wx, traceback
           wx.CallAfter(dialog.showtraceback,
                        parent=None,
                        txt='Failed to evaluate expression (psi0)',
                        title='Error',
                        traceback=traceback.format_exc())
           return
        
        self.psi0_txt = v[0]           
        self.essential_bdr = str(v[1])
        self.material_weighting = material_weighting_opts.index(v[2])

    def preprocess_params(self, engine):
        super(EM1D_Div, self).preprocess_params(engine)
        mesh = engine.get_mesh(mm=self)
        exterior_bdr, internal_bdr = self.get_root_phys().get_domain_bdr(
            mesh, self._sel_index)
        self._essential_bdr_ns = {'exterior_bdr': exterior_bdr,
                                  'internal_bdr': internal_bdr}

    def get_essential_idx(self, idx):
        if idx in (0, 1, 2): 
            return []
        else:
            if self.essential_bdr.strip() == '': return []
            bdr = eval(self.essential_bdr, self._global_ns,
                       self._essential_bdr_ns)
            return [int(x) for x in np.atleast_1d(bdr)]

    def has_mixed_contribution(self):
        return True

    def get_mixedbf_loc(self):
        '''
        r, c, and flag of MixedBilinearForm
           flag1 : take transpose
           flag2 : take conj
        '''
        return [(3, 0, -1, -1), (3, 0, 1, 1),
                (3, 1, -1, -1), (3, 1, 1, 1),
                (3, 2, -1, -1), (3, 2, 1, 1)]

    ''' 
    def postprocess_extra(self, sol, flag, sol_extra):
        name = 'psi_div'
        sol_extra[name] = np.array(sol)
    '''

    def add_mix_contribution2(self, engine, mbf, r, c, is_trans, is_conj,
                              real=True):
        dprint1("Add Mixed contribution: " + str((r, c, is_trans, is_conj, real)))
        domains = [engine.find_domain_by_index(self.get_root_phys(), x,
                                               check_enabled = True)
                   for x in self._sel_index]
        
        self.set_integrator_realimag_mode(real)        
        for dom, idx in zip(domains, self._sel_index):
            qx, qy, qz, ky, kz = dom.get_div_coeffs_cmpt(c)
            if self.material_weighting == 1:  # div(E)=0
                qx, qy, qz = [PyComplexConstant(float(c == j))
                              for j in range(3)]

            # -integral(q' * (Q E)_x), plus the Fourier y/z derivatives.
            transverse = (qy * ky + qz * kz) * 1j
            if is_conj:
                qx = qx.conj()
                transverse = transverse.conj()
            self.add_integrator(engine, 'div_x', qx,
                                mbf.AddDomainIntegrator,
                                mfem.MixedScalarWeakDerivativeIntegrator,
                                idx=[idx], transpose=is_trans)
            self.add_integrator(engine, 'div_yz', transverse,
                                mbf.AddDomainIntegrator,
                                mfem.MixedScalarMassIntegrator,
                                idx=[idx], transpose=is_trans)
            
    def apply_essential(self, engine, gf, real = False, kfes = 0):
        if kfes in (0, 1, 2):
           return
        
        psi0 = complex(self.psi0_txt)
        
        value = np.real(psi0) if real else np.imag(psi0)
        coeff = mfem.ConstantCoefficient(float(value))

        mesh = engine.get_mesh(mm = self)        
        ibdr = mesh.bdr_attributes.ToList()
        bdr_attr = [0]*mesh.bdr_attributes.Max()

        ess_bdr = self.get_essential_idx(kfes)      
        dprint1("Essential boundaries", ess_bdr)
 
        for idx in ess_bdr:
            bdr_attr[idx-1] = 1
        gf.ProjectBdrCoefficient(coeff, mfem.intArray(bdr_attr))

    def add_bf_contribution(self, engine, a, real = True, kfes=0):
        '''
        no dialoganl element except for essentail DoF
        '''
        pass
        
