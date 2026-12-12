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
from petram.mesh.mesh_model import Mesh1D
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.em1d.em1d_model import EM1D
from petram.phys.em1d.em1d_model import EM1D_DefDomain
from petram.phys.em1d.em1d_vac import EM1D_Vac
from petram.phys.em1d.em1d_div import EM1D_Div
from petram.phys.em1d.em1d_model import EM1D_DefBdry
from petram.phys.em1d.em1d_port import EM1D_Port
from petram.phys.em1d.em1d_model import EM1D_DefPair
from petram.phys.aux_variable import AUX_Variable
from petram.mfem_model import MFEM_InitRoot
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.solver_model import SolveStep
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU
from collections import OrderedDict

def make_model():
    obj1 = MFEM_ModelRoot()
    obj1.root_path = '/tmp/piscope_shiraiwa/bastet01.pid2177894/.###ifigure_home_shiraiwa_src_TwoPiTest_piscope_projects_em1d_planewave.pfz/proj/model1/mfem'
    obj1.model_path = '/home/shiraiwa/src/TwoPiTest/piscope_projects'
    obj1.pkg_versions = {'petram_extraphysnumba': '25.11.28', 'petram_extraphys': '25.11.28', 'petram_dpg': '26.6.29', 'petram_rfp': '26.12.3', 'petram_rf': '26.12.9', 'petram_ds': '1.4.0', 'petram': '26.12.9', 'petram_whp': '25.11.28'}
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot)
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot)
    obj4 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot)
    obj5 = obj4.add_node(name = "MFEMMesh1", cls = MFEMMesh)
    obj6 = obj5.add_node(name = "Mesh1D", cls = Mesh1D)
    obj6.enabled = False
    obj6.length_txt = '3*3e8/freq1, 3*3e8/freq1'
    obj6.nsegs_txt = '100, 100'
    obj7 = obj5.add_node(name = "Mesh1D1", cls = Mesh1D)
    obj7.length_txt = '0.5, 0.5'
    obj7.nsegs_txt = '100, 100'
    obj8 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot)
    obj9 = obj8.add_node(name = "EM1D1", cls = EM1D)
    obj9.order_txt = '3'
    obj9.freq_txt = 'freq1'
    obj10 = obj9.add_node(name = "Domain", cls = EM1D_DefDomain)
    obj11 = obj10.add_node(name = "Vac1", cls = EM1D_Vac)
    obj11.sel_index_txt = '2'
    obj11.epsilonr_txt = '1'
    obj11.mur_txt = '4'
    obj11.sigma_txt = '0j'
    obj11.ky_txt = 'k1y'
    obj11.kz_txt = 'k1z'
    obj12 = obj10.add_node(name = "Vac2", cls = EM1D_Vac)
    obj12.sel_index_txt = '1'
    obj12.epsilonr_txt = '(1+0j)'
    obj12.mur_txt = '(1+0j)'
    obj12.sigma_txt = '0j'
    obj12.ky_txt = 'k1y'
    obj12.kz_txt = 'k1z'
    obj13 = obj10.add_node(name = "Div1", cls = EM1D_Div)
    obj13.enabled = False
    obj13.sel_index_txt = 'all'
    obj14 = obj9.add_node(name = "Boundary", cls = EM1D_DefBdry)
    obj15 = obj14.add_node(name = "Port1", cls = EM1D_Port)
    obj15.sel_index_txt = '1'
    obj15.inc_phase_txt = '0.0'
    obj15.epsilonr_txt = '(1+0j)'
    obj15.mur_txt = '(1+0j)'
    obj15.ky_txt = 'k1y'
    obj15.kz_txt = 'k1z'
    obj15.port_idx = '1'
    obj16 = obj14.add_node(name = "Port2", cls = EM1D_Port)
    obj16.sel_index_txt = '3'
    obj16.inc_amp_y_txt = '0.0'
    obj16.inc_phase_txt = '0.0'
    obj16.epsilonr_txt = '(1+0j)'
    obj16.mur_txt = '4'
    obj16.ky_txt = 'k1y'
    obj16.kz_txt = 'k1z'
    obj16.port_idx = '2'
    obj17 = obj9.add_node(name = "Pair", cls = EM1D_DefPair)
    obj18 = obj9.add_node(name = "Variable1", cls = AUX_Variable)
    obj18.enabled = False
    obj18.aux_connection = OrderedDict({0: ('EM1D1', 0)})
    obj18.oprt1_0 = ''
    obj18.oprt1_0_txt = ''
    obj18.oprt2_0 = ''
    obj18.oprt2_0_txt = ''
    obj19 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot)
    obj20 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot)
    obj21 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot)
    obj22 = obj21.add_node(name = "SolveStep1", cls = SolveStep)
    obj23 = obj22.add_node(name = "Stationary1", cls = StdSolver)
    obj23.phys_model = 'EM1D1'
    obj24 = obj23.add_node(name = "SuperLU1", cls = SuperLU)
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