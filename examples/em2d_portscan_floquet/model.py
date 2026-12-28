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
from petram.mesh.mesh_model import Mesh2D
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.em2d.em2d_model import EM2D
from petram.phys.em2d.em2d_model import EM2D_DefDomain
from petram.phys.em2d.em2d_vac import EM2D_Vac
from petram.phys.em2d.em2d_model import EM2D_DefBdry
from petram.phys.em2d.em2d_port import EM2D_Port
from petram.phys.em2d.em2d_model import EM2D_DefPair
from petram.phys.em2d.em2d_floquet import EM2D_Floquet
from petram.mfem_model import MFEM_InitRoot
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.parametric import Parametric
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU
from collections import OrderedDict

def make_model():
    saved_data_version = 1
    obj1 = MFEM_ModelRoot(use_saved_version=saved_data_version)
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot, version=saved_data_version)
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot, version=saved_data_version)
    obj4 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot, version=saved_data_version)
    obj5 = obj4.add_node(name = "Mesh1", cls = MFEMMesh, version=saved_data_version)
    obj6 = obj5.add_node(name = "Mesh2D1", cls = Mesh2D, version=saved_data_version)
    obj6.xlength_txt = '0.085'
    obj6.ylength_txt = '0.055'
    obj6.xnsegs_txt = '26'
    obj6.ynsegs_txt = '13'
    obj6.refine = 0
    obj7 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot, version=saved_data_version)
    obj8 = obj7.add_node(name = "EM2D1", cls = EM2D, version=saved_data_version)
    obj8.order_txt = '3'
    obj8.freq_txt = 'frequency'
    obj8.coeffnorm_txt = '1.2566370614359173e-06'
    obj9 = obj8.add_node(name = "Domain", cls = EM2D_DefDomain, version=saved_data_version)
    obj10 = obj9.add_node(name = "Fill", cls = EM2D_Vac, version=saved_data_version)
    obj10.sel_index_txt = '1'
    obj10.sigma_txt = 'conductivity'
    obj10.Nz_txt = 'guide_kz'
    obj11 = obj8.add_node(name = "Boundary", cls = EM2D_DefBdry, version=saved_data_version)
    obj12 = obj11.add_node(name = "Port1", cls = EM2D_Port, version=saved_data_version)
    obj12.sel_index_txt = '1'
    obj12.sigma_txt = 'conductivity'
    obj12.kz_txt = 'guide_kz'
    obj12.modemn = 'Floquet(MM)'
    obj12.mode_settings = {'retained': 'TE(0,0) TM(0,0) TE(0,-1) TM(0,1) TE(0,2)', 'candidate_count': None, 'excitation': {'TE(0,0)': {'power': '1', 'phase': '0'}, 'TM(0,0)': {'power': '0', 'phase': '0'}, 'TE(0,-1)': {'power': '0', 'phase': '0'}, 'TM(0,1)': {'power': '0', 'phase': '0'}, 'TE(0,2)': {'power': '0', 'phase': '0'}}}
    obj13 = obj11.add_node(name = "Port2", cls = EM2D_Port, version=saved_data_version)
    obj13.sel_index_txt = '2'
    obj13.sigma_txt = 'conductivity'
    obj13.kz_txt = 'guide_kz'
    obj13.port_idx = 2
    obj13.modemn = 'Floquet(MM)'
    obj13.mode_settings = {'retained': 'TE(0,0) TM(0,0) TE(0,-1) TM(0,1) TE(0,2)', 'candidate_count': None, 'excitation': {'TE(0,0)': {'power': '0', 'phase': '0'}, 'TM(0,0)': {'power': '0', 'phase': '0'}, 'TE(0,-1)': {'power': '0', 'phase': '0'}, 'TM(0,1)': {'power': '0', 'phase': '0'}, 'TE(0,2)': {'power': '0', 'phase': '0'}}}
    obj14 = obj8.add_node(name = "Pair", cls = EM2D_DefPair, version=saved_data_version)
    obj15 = obj14.add_node(name = "FloquetSides", cls = EM2D_Floquet, version=saved_data_version)
    obj15.dphase_txt = 'floquet_phase'
    obj15.tol_txt = '1e-9'
    obj15.sel_index_txt = '3, 4'
    obj15.src_index_txt = '4'
    obj16 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot, version=saved_data_version)
    obj17 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot, version=saved_data_version)
    obj18 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot, version=saved_data_version)
    obj19 = obj18.add_node(name = "Parametric1", cls = Parametric, version=saved_data_version)
    obj19.assembly_method = 1
    obj19.scanner = 'PortScan()'
    obj20 = obj19.add_node(name = "Stationary1", cls = StdSolver, version=saved_data_version)
    obj20.phys_model = 'EM2D1'
    obj21 = obj20.add_node(name = "SuperLU1", cls = SuperLU, version=saved_data_version)
    source_dir = os.path.dirname(os.path.realpath(__file__))
    obj1['General'].model_source = source_dir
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
    model.root_path = os.getcwd()
    model.model_path = os.getcwd()
    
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