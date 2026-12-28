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
from petram.phys.em2da.em2da_model import EM2Da
from petram.phys.em2da.em2da_model import EM2Da_DefDomain
from petram.phys.em2da.em2da_vac import EM2Da_Vac
from petram.phys.em2da.em2da_model import EM2Da_DefBdry
from petram.phys.em2da.em2da_axis import EM2Da_Axis
from petram.phys.em2da.em2da_pec import EM2Da_PEC
from petram.phys.em2da.em2da_h import EM2Da_H
from petram.phys.em2da.em2da_port import EM2Da_Port
from petram.phys.em2da.em2da_model import EM2Da_DefPair
from petram.mfem_model import MFEM_InitRoot
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.solver_model import SolveStep
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU
from collections import OrderedDict

def make_model():
    saved_data_version = 1
    obj1 = MFEM_ModelRoot(use_saved_version=saved_data_version)
    obj1.pkg_versions = {'petram_rf': '26.12.26', 'petram': '26.12.26', 'petram_dpg': '26.6.29', 'petram_rfp': '26.12.3', 'petram_extra': '26.12.26', 'petram_ds': '1.4.0', 'petram_whp': '25.11.28'}
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot, version=saved_data_version)
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot, version=saved_data_version)
    obj4 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot, version=saved_data_version)
    obj5 = obj4.add_node(name = "MFEMMesh1", cls = MFEMMesh, version=saved_data_version)
    obj6 = obj5.add_node(name = "Mesh2D1", cls = Mesh2D, version=saved_data_version)
    obj6.xlength_txt = 'radius'
    obj6.ylength_txt = 'length'
    obj6.xnsegs_txt = 'nr0'
    obj6.ynsegs_txt = 'nz0'
    obj6.refine = 0
    obj7 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot, version=saved_data_version)
    obj8 = obj7.add_node(name = "EM2Da1", cls = EM2Da, version=saved_data_version)
    obj8.order_txt = 'field_order'
    obj8.freq_txt = 'frequency'
    obj9 = obj8.add_node(name = "Domain", cls = EM2Da_DefDomain, version=saved_data_version)
    obj10 = obj9.add_node(name = "Fill", cls = EM2Da_Vac, version=saved_data_version)
    obj10.sel_index_txt = 'all'
    obj10.epsilonr_txt = '(1+0j)'
    obj10.mur_txt = '(1+0j)'
    obj10.sigma_txt = 'sigma0'
    obj10.t_mode_txt = 'harmonic'
    obj11 = obj8.add_node(name = "Boundary", cls = EM2Da_DefBdry, version=saved_data_version)
    obj12 = obj11.add_node(name = "Axis", cls = EM2Da_Axis, version=saved_data_version)
    obj12.sel_index_txt = '1'
    obj12.t_mode_txt = 'harmonic'
    obj13 = obj11.add_node(name = "WallAndCap", cls = EM2Da_PEC, version=saved_data_version)
    obj13.sel_index_txt = '2'
    obj14 = obj11.add_node(name = "TE11Drive", cls = EM2Da_H, version=saved_data_version)
    obj14.enabled = False
    obj14.sel_index_txt = '3'
    obj14.ht_r_txt = '=-drive_factor * ephi_profile(r)'
    obj14.ht_phi_txt = '=drive_factor * er_profile(r)'
    obj14.ht_z_txt = '0.0'
    obj15 = obj11.add_node(name = "Port1", cls = EM2Da_Port, version=saved_data_version)
    obj15.sel_index_txt = '3'
    obj15.inc_amp_txt = '(1+0j)'
    obj15.inc_phase_txt = '0.0'
    obj15.epsilonr_txt = '(1+0j)'
    obj15.mur_txt = '(1+0j)'
    obj15.sigma_txt = 'sigma0'
    obj15.t_mode_txt = 'harmonic'
    obj15.port_idx = '1'
    obj15.modemn = 'Circular(MM)'
    obj15.mode_settings = {'Circular(MM)': {'retained': 'TE(1,1) TM(1,1) TE(1,2)', 'excitation': {'TE(1,1)': {'power': '1', 'phase': '0'}, 'TM(1,1)': {'power': '0', 'phase': '0'}, 'TE(1,2)': {'power': '0', 'phase': '0'}}, 'candidate_count': 6}}
    obj16 = obj11.add_node(name = "Port2", cls = EM2Da_Port, version=saved_data_version)
    obj16.sel_index_txt = '4'
    obj16.inc_amp_txt = '(1+0j)'
    obj16.inc_phase_txt = '0.0'
    obj16.epsilonr_txt = '(1+0j)'
    obj16.mur_txt = '(1+0j)'
    obj16.sigma_txt = 'sigma0'
    obj16.t_mode_txt = 'harmonic'
    obj16.port_idx = '2'
    obj16.modemn = 'Circular(MM)'
    obj16.mode_settings = {'Circular(MM)': {'retained': 'TE(1,1) TM(1,1) TE(1,2)', 'excitation': {'TE(1,1)': {'power': '0', 'phase': '0'}, 'TM(1,1)': {'power': '0', 'phase': '0'}, 'TE(1,2)': {'power': '0', 'phase': '0'}}, 'candidate_count': 6}}
    obj17 = obj8.add_node(name = "Pair", cls = EM2Da_DefPair, version=saved_data_version)
    obj18 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot, version=saved_data_version)
    obj19 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot, version=saved_data_version)
    obj20 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot, version=saved_data_version)
    obj21 = obj20.add_node(name = "SolveStep1", cls = SolveStep, version=saved_data_version)
    obj22 = obj21.add_node(name = "Stationary1", cls = StdSolver, version=saved_data_version)
    obj22.phys_model = 'EM2Da1'
    obj23 = obj22.add_node(name = "SuperLU1", cls = SuperLU, version=saved_data_version)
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