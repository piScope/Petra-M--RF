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
from petram.geom.occ_geom_model import OCCGeom
from petram.geom.geom_primitives import CircleOCC
from petram.geom.geom_primitives import Extrude
from petram.mfem_model import MFEM_MeshRoot
from petram.mesh.gmsh_mesh_model import GmshMesh
from petram.mesh.gmsh_mesh_actions import FreeVolume
from petram.mesh.mesh_model import MFEMMesh
from petram.mesh.mesh_model import MeshFile
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.em3d.em3d_model import EM3D
from petram.phys.em3d.em3d_model import EM3D_DefDomain
from petram.phys.em3d.em3d_vac import EM3D_Vac
from petram.phys.em3d.em3d_model import EM3D_DefBdry
from petram.phys.em3d.em3d_pec import EM3D_PEC
from petram.phys.em3d.em3d_port import EM3D_Port
from petram.phys.em3d.em3d_model import EM3D_DefPair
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
    obj2.mesh_gen = 'GmshMesh1'
    obj2.geom_gen = 'CADSequence1'
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot, version=saved_data_version)
    obj4 = obj3.add_node(name = "CADSequence1", cls = OCCGeom, version=saved_data_version)
    obj4.geom_finalized = True
    obj4.geom_timestamp = 'Sun Dec 27 14:38:08 2026'
    obj4.maxthreads = 2
    obj5 = obj4.add_node(name = "Circle1", cls = CircleOCC, version=saved_data_version)
    obj5.radius_txt = '0.01'
    obj5.num_points_txt = '4'
    obj6 = obj4.add_node(name = "Extrude1", cls = Extrude, version=saved_data_version)
    obj6.ex_target_txt = 'f1'
    obj6.exlen_txt = '0.2'
    obj7 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot, version=saved_data_version)
    obj8 = obj7.add_node(name = "GmshMesh1", cls = GmshMesh, version=saved_data_version)
    obj8.geom_group = 'CADSequence1'
    obj8.use_ho = True
    obj8.geom_timestamp = 'Sun Dec 27 14:38:08 2026'
    obj9 = obj8.add_node(name = "FreeVolume1", cls = FreeVolume, version=saved_data_version)
    obj9.clmax_txt = '0.003'
    obj9.clmin_txt = '0.003'
    obj9.resolution_txt = '5'
    obj9.growth_txt = '1.0'
    obj10 = obj7.add_node(name = "MFEMMesh1", cls = MFEMMesh, version=saved_data_version)
    obj11 = obj10.add_node(name = "MeshFile1", cls = MeshFile, version=saved_data_version)
    obj11.refine = 1
    obj12 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot, version=saved_data_version)
    obj13 = obj12.add_node(name = "EM3D1", cls = EM3D, version=saved_data_version)
    obj13.order_txt = '2'
    obj13.freq_txt = '10.0e9'
    obj14 = obj13.add_node(name = "Domain", cls = EM3D_DefDomain, version=saved_data_version)
    obj15 = obj14.add_node(name = "Vac1", cls = EM3D_Vac, version=saved_data_version)
    obj15.sel_index_txt = 'all'
    obj15.epsilonr_txt = '(1+0j)'
    obj15.mur_txt = '(1+0j)'
    obj15.sigma_txt = 'sigma0'
    obj16 = obj13.add_node(name = "Boundary", cls = EM3D_DefBdry, version=saved_data_version)
    obj17 = obj16.add_node(name = "PEC1", cls = EM3D_PEC, version=saved_data_version)
    obj17.sel_index_txt = 'remaining'
    obj18 = obj16.add_node(name = "Port1", cls = EM3D_Port, version=saved_data_version)
    obj18.sel_index_txt = '5'
    obj18.epsilonr_txt = '(1+0j)'
    obj18.mur_txt = '(1+0j)'
    obj18.sigma_txt = 'sigma0'
    obj18.port_idx = '1'
    obj18.ref_pt = '3'
    obj18.modemn = 'Circular(MM)'
    obj18.mode_settings = {'Circular(MM)': {'retained': 'TE(1,1) TE(-1,1)', 'excitation': {'TE(1,1)': {'power': '1.0', 'phase': '0.0'}, 'TE(-1,1)': {'power': '0', 'phase': '0'}}, 'candidate_count': None}}
    obj19 = obj13.add_node(name = "Pair", cls = EM3D_DefPair, version=saved_data_version)
    obj20 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot, version=saved_data_version)
    obj21 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot, version=saved_data_version)
    obj22 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot, version=saved_data_version)
    obj23 = obj22.add_node(name = "SolveStep1", cls = SolveStep, version=saved_data_version)
    obj23.use_geom_gen = True
    obj23.use_mesh_gen = True
    obj24 = obj23.add_node(name = "Stationary1", cls = StdSolver, version=saved_data_version)
    obj24.phys_model = 'EM3D1'
    obj25 = obj24.add_node(name = "SuperLU1", cls = SuperLU, version=saved_data_version)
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