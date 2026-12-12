import os
import os

if __name__=="__main__":
    from mfem.common.arg_parser import ArgParser
    parser = ArgParser(description="PetraM sciprt")
    parser.add_argument("-s", "--force-serial", 
                     action = "store_true", 
                     default = True,
                     help="Use serial model even if nproc > 1.")
    parser.add_argument("-p", "--force-parallel", 
                     action = "store_true", 
                     default = False,
                     help="Use parallel model even if nproc = 1.")
    parser.add_argument("-d", "--debug-param", 
                     action = "store", 
                     default = 1, type=int) 

    args = parser.parse_args()
    if args.force_parallel:
        use_parallel = True
        args.force_serial = False
    else:
        use_parallel = False

    import  petram.mfem_config as mfem_config
    mfem_config.use_parallel = use_parallel
    debug_level=args.debug_param

    os.environ["PETRAM_ARRAY_ID"] = "0"
    os.environ["PETRAM_ARRAY_COUNT"] = "1"

# this is needed if this file is being imported
if not "use_parallel" in locals():
    use_parallel = False
#set default parallel/serial flag
if use_parallel:
    from mpi4py import MPI
    num_proc = MPI.COMM_WORLD.size
    myid = MPI.COMM_WORLD.rank
else:
    myid = 0
    num_proc = 1

from numpy import sin
from numpy import cos
from numpy import tan
from petram.helper.variables import cosd
from petram.helper.variables import sind
from petram.helper.variables import tand
from numpy import arctan
from numpy import arctan2
from numpy import exp
from numpy import log10
from numpy import log
from numpy import log2
from numpy import sqrt
from numpy import abs
from numpy import conj
from numpy import real
from numpy import imag
from numpy import sum
from numpy import dot
from numpy import vdot
from numpy import array
from numpy import cross
from numpy import min
from numpy import sign
from numpy import ones
from numpy import eye
from numpy import diag
from numpy import zeros
from numpy.linalg import inv
from numpy.linalg import norm
from numpy import linspace
from numpy import logspace
from numpy import hstack
from numpy import vstack
from numpy import dstack
from numpy import stack
from petram.solver.parametric_scanner import Scan

from petram.mfem_model import MFEM_ModelRoot
from petram.mfem_model import MFEM_GeneralRoot
from petram.mfem_model import MFEM_GeomRoot
from petram.mfem_model import MFEM_MeshRoot
from petram.mesh.mesh_model import MFEMMesh
from petram.mesh.mesh_model import Mesh3D
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.em3d.em3d_model import EM3D
from petram.phys.em3d.em3d_model import EM3D_DefDomain
from petram.phys.em3d.em3d_vac import EM3D_Vac
from petram.phys.em3d.em3d_pml import EM3D_LinearPML
from petram.phys.em3d.em3d_div import EM3D_Div
from petram.phys.em3d.em3d_model import EM3D_DefBdry
from petram.phys.em3d.em3d_e import EM3D_E
from petram.phys.em3d.em3d_model import EM3D_DefPair
from petram.phys.em3d.em3d_floquet import EM3D_Floquet
from petram.mfem_model import MFEM_InitRoot
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.solver_model import SolveStep
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU
from petram.solver.mumps_model import MUMPS
from collections import OrderedDict

def make_model():
    obj1 = MFEM_ModelRoot()
    obj1.root_path = '/tmp/piscope_shiraiwa/bastet01.pid232736/.###ifigure_home_shiraiwa_src_TwoPiTest_piscope_projects_em3d_periodic2.pfz/proj/model1/mfem'
    obj1.model_path = '/home/shiraiwa/src/TwoPiTest/piscope_projects'
    obj1.pkg_versions = {'petram_extraphysnumba': '25.11.28', 'petram_extraphys': '25.11.28', 'petram_dpg': '26.6.29', 'petram_rfp': '26.12.3', 'petram_rf': '26.12.9', 'petram_ds': '1.4.0', 'petram': '26.12.9', 'petram_whp': '25.11.28'}
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot)
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot)
    obj4 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot)
    obj5 = obj4.add_node(name = "MFEMMesh1", cls = MFEMMesh)
    obj6 = obj5.add_node(name = "Mesh3D", cls = Mesh3D)
    obj6.xlength_txt = '0.25, 0.5, 0.5'
    obj6.ylength_txt = '0.1'
    obj6.zlength_txt = '0.1'
    obj6.xnsegs_txt = '13, 25, 25'
    obj6.ynsegs_txt = '4'
    obj6.znsegs_txt = '4'
    obj7 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot)
    obj8 = obj7.add_node(name = "EM3D1", cls = EM3D)
    obj8.order_txt = 'order'
    obj9 = obj8.add_node(name = "Domain", cls = EM3D_DefDomain)
    obj10 = obj9.add_node(name = "Vac1", cls = EM3D_Vac)
    obj10.sel_index_txt = '1'
    obj10.epsilonr_txt = 'eps2'
    obj10.mur_txt = 'mu2'
    obj10.sigma_txt = '0.0'
    obj11 = obj10.add_node(name = "LinearPML1", cls = EM3D_LinearPML)
    obj11.stretch_txt = '(2+2j)'
    obj11.s_order_txt = '1.0'
    obj11.stretch_dir = [True, False, False]
    obj11.ref_point = '6'
    obj12 = obj9.add_node(name = "Vac3", cls = EM3D_Vac)
    obj12.sel_index_txt = '2'
    obj12.epsilonr_txt = 'eps2'
    obj12.mur_txt = 'mu2'
    obj12.sigma_txt = '0j'
    obj13 = obj9.add_node(name = "Vac2", cls = EM3D_Vac)
    obj13.sel_index_txt = '3'
    obj13.epsilonr_txt = '(1+0j)'
    obj13.mur_txt = '(1+0j)'
    obj13.sigma_txt = '0j'
    obj14 = obj9.add_node(name = "Div1", cls = EM3D_Div)
    obj14.enabled = False
    obj14.sel_index_txt = 'all'
    obj15 = obj8.add_node(name = "Boundary", cls = EM3D_DefBdry)
    obj16 = obj15.add_node(name = "E1", cls = EM3D_E)
    obj16.sel_index_txt = '4'
    obj16.E_y_txt = '=1*exp(1j*k1y*y + 1j*k1z*z)'
    obj17 = obj8.add_node(name = "Pair", cls = EM3D_DefPair)
    obj18 = obj17.add_node(name = "Floquet1", cls = EM3D_Floquet)
    obj18.dphase_txt = 'k1y*0.1*180/pi'
    obj18.map_to_v = 'z'
    obj18.sel_index_txt = '8, 9, 10'
    obj18.src_index_txt = '5, 6, 7'
    obj19 = obj17.add_node(name = "Floquet2", cls = EM3D_Floquet)
    obj19.dphase_txt = 'k1z*0.1*180/pi'
    obj19.sel_index_txt = '14, 15, 16'
    obj19.src_index_txt = '11, 12, 13'
    obj20 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot)
    obj21 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot)
    obj22 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot)
    obj23 = obj22.add_node(name = "SolveStep1", cls = SolveStep)
    obj24 = obj23.add_node(name = "Stationary1", cls = StdSolver)
    obj24.phys_model = 'EM3D1'
    obj25 = obj24.add_node(name = "SuperLU1", cls = SuperLU)
    obj25.enabled = False
    obj25.superlu_backend = 'SuperLU_DIST'
    obj25.col_permute_txt = 'METIS'
    obj26 = obj24.add_node(name = "MUMPS1", cls = MUMPS)
    return obj1

if __name__ == "__main__":
    if (myid == 0): parser.print_options(args)

    import time, datetime
    stime = time.time()
    
    if mfem_config.use_parallel:
        from petram.engine import ParallelEngine as Eng
    else:
        from petram.engine import SerialEngine as Eng
    
    import petram.debug as debug
    debug.set_debug_level(debug_level)
    
    model = make_model()
    
    eng = Eng(model = model)
    eng.show_environment()
    
    solvers = eng.run_build_ns()
    
    is_first = True
    for s in solvers:
        s.run(eng, is_first=is_first)
        is_first=False
    
    eng.show_variables()
    if myid == 0:
        print("End Time " + 
              datetime.datetime.now().strftime("%Y_%m_%d_%H_%M_%S_%f"))
        print("Total Elapsed Time: " + str(time.time()-stime) + "s")
        print("Petra-M Normal End")
