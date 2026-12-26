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
from petram.geom.geom_primitives import Difference
from petram.geom.geom_primitives import Extrude
from petram.geom.geom_primitives import Array
from petram.mfem_model import MFEM_MeshRoot
from petram.mesh.mesh_model import MFEMMesh
from petram.mesh.mesh_model import MeshFile
from petram.mesh.mesh_model import UniformRefinement
from petram.mesh.gmsh_mesh_model import GmshMesh
from petram.mesh.gmsh_mesh_actions import FreeVolume
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.em3d.em3d_model import EM3D
from petram.phys.em3d.em3d_model import EM3D_DefDomain
from petram.phys.em3d.em3d_vac import EM3D_Vac
from petram.phys.em3d.em3d_anisotropic import EM3D_Anisotropic
from petram.phys.em3d.em3d_model import EM3D_DefBdry
from petram.phys.em3d.em3d_pec import EM3D_PEC
from petram.phys.em3d.em3d_port import EM3D_Port
from petram.phys.em3d.em3d_cont import EM3D_Continuity
from petram.phys.em3d.em3d_portload import EM3D_PortLoad
from petram.phys.em3d.em3d_model import EM3D_DefPair
from petram.mfem_model import MFEM_InitRoot
from petram.init_model import InitSetting
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.solver_model import SolveStep
from petram.solver.std_solver_model import StdSolver
from petram.solver.mumps_model import MUMPS
from petram.solver.gmres_model import GMRES
from petram.solver.strumpack_model import Strumpack
from petram.solver.superlu_model import SuperLU
from collections import OrderedDict

def make_model():
    saved_data_version = 1
    source_dir = os.path.dirname(os.path.realpath(__file__))
    obj1 = MFEM_ModelRoot(use_saved_version=saved_data_version)
    obj1.root_path = os.getcwd()
    obj1.model_path = source_dir
    obj1.pkg_versions = {'petram_dpg': '26.6.29', 'petram_extra': '26.12.25', 'petram_rfp': '26.12.3', 'petram_rf': '26.12.9', 'petram_ds': '1.4.0', 'petram': '26.12.9', 'petram_whp': '25.11.28'}
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot, version=saved_data_version)
    obj2.debug_numba_jit = 'on'
    obj2.model_source = source_dir
    obj2.sel_index_txt = 'remaining'
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot, version=saved_data_version)
    obj3.sel_index_txt = 'remaining'
    obj4 = obj3.add_node(name = "OCCSequence1", cls = OCCGeom, version=saved_data_version)
    obj4.geom_finalized = True
    obj4.geom_timestamp = 'Sat Dec 26 06:40:07 2026'
    obj4.maxthreads = 2
    obj5 = obj4.add_node(name = "Circle1", cls = CircleOCC, version=saved_data_version)
    obj5.center_m_txt = '[0, 0, 0]'
    obj5.ax1_m_txt = '[1, 0, 0]'
    obj5.ax2_m_txt = '[0, 1, 0]'
    obj5.radius_txt = '0.03'
    obj5.num_points_txt = '2'
    obj6 = obj4.add_node(name = "Circle2", cls = CircleOCC, version=saved_data_version)
    obj6.center_m_txt = '[0, 0, 0]'
    obj6.ax1_m_txt = '[1, 0, 0]'
    obj6.ax2_m_txt = '[0, 1, 0]'
    obj6.radius_txt = '0.01'
    obj6.num_points_txt = '2'
    obj7 = obj4.add_node(name = "Difference1", cls = Difference, version=saved_data_version)
    obj7.objplus_txt = 'ps1'
    obj7.objminus_txt = 'ps2'
    obj8 = obj4.add_node(name = "Extrude1", cls = Extrude, version=saved_data_version)
    obj8.ex_target_txt = 'f3'
    obj8.taxis_m_txt = '[0, 0, 1]'
    obj8.exlen_txt = '0.2'
    obj9 = obj4.add_node(name = "Array1", cls = Array, version=saved_data_version)
    obj9.target_object_txt = 'v1'
    obj9.array_count_txt = '2'
    obj9.displacement_x_txt = '0'
    obj9.displacement_y_txt = '0.1'
    obj9.displacement_z_txt = '0.'
    obj9.displacement_m_txt = '[1, 0, 0]'
    obj10 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot, version=saved_data_version)
    obj10.sel_index_txt = 'remaining'
    obj11 = obj10.add_node(name = "MeshGroup1", cls = MFEMMesh, version=saved_data_version)
    obj11.enabled = False
    obj11.sel_index_txt = 'remaining'
    obj12 = obj11.add_node(name = "MeshFile1", cls = MeshFile, version=saved_data_version)
    obj12.sel_index_txt = 'remaining'
    obj12.path = '{model}/../mesh/waveguide.mesh'
    obj12.refine = 1
    obj13 = obj11.add_node(name = "UniformRefinement1", cls = UniformRefinement, version=saved_data_version)
    obj13.sel_index_txt = 'remaining'
    obj13.num_refine = '1'
    obj14 = obj10.add_node(name = "MeshGroup2", cls = MFEMMesh, version=saved_data_version)
    obj15 = obj14.add_node(name = "MeshFile1", cls = MeshFile, version=saved_data_version)
    obj15.path = '{source}/../../mesh/double_coax.msh'
    obj15.refine = 1
    obj15.fix_numbering = True
    obj15.use_2nd = True
    obj16 = obj10.add_node(name = "GmshMesh1", cls = GmshMesh, version=saved_data_version)
    obj16.geom_group = 'OCCSequence1'
    obj16.use_ho = True
    obj16.geom_timestamp = 'Sat Dec 26 06:40:07 2026'
    obj17 = obj16.add_node(name = "FreeVolume1", cls = FreeVolume, version=saved_data_version)
    obj17.clmax_txt = '0.02'
    obj17.clmin_txt = '0.01'
    obj17.resolution_txt = '5'
    obj17.growth_txt = '2'
    obj18 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot, version=saved_data_version)
    obj18.sel_index_txt = 'remaining'
    obj19 = obj18.add_node(name = "EM3D1", cls = EM3D, version=saved_data_version)
    obj19.order_txt = '2'
    obj19.freq_txt = '2e9'
    obj20 = obj19.add_node(name = "Domain", cls = EM3D_DefDomain, version=saved_data_version)
    obj20.epsilonr_txt = array(1.)
    obj20.mur_txt = array(1.)
    obj20.sigma_txt = array(0.)
    obj20.Einit_m_txt = '[0, 0, 0]'
    obj21 = obj20.add_node(name = "Vac1", cls = EM3D_Vac, version=saved_data_version)
    obj21.sel_index_txt = 'all'
    obj21.epsilonr_txt = '1'
    obj21.mur_txt = '1.0'
    obj21.sigma_txt = '0.0'
    obj21.Einit_y_txt = '1'
    obj21.Einit_m_txt = '[0, 0, 0]'
    obj21.use_Einit = True
    obj21.nl_config = [False, {'epsilonr': []}]
    obj22 = obj20.add_node(name = "Anisotropic1", cls = EM3D_Anisotropic, version=saved_data_version)
    obj22.enabled = False
    obj22.sel_index_txt = 'all'
    obj22.epsilonr_m_txt = '=epsilonr'
    obj22.mur_m_txt = '[[1., 0., 0.],       [0., 1., 0.],       [0., 0., 1.]]'
    obj22.sigma_m_txt = '[[0., 0., 0.],       [0., 0., 0.],       [0., 0., 0.]]'
    obj22.Einit_m_txt = '[0, 0, 0]'
    obj23 = obj19.add_node(name = "Boundary", cls = EM3D_DefBdry, version=saved_data_version)
    obj23.Einit_m_txt = '[0, 0, 0]'
    obj24 = obj23.add_node(name = "PEC1", cls = EM3D_PEC, version=saved_data_version)
    obj24.sel_index_txt = 'remaining'
    obj24.Einit_m_txt = '[0, 0, 0]'
    obj25 = obj23.add_node(name = "Port1", cls = EM3D_Port, version=saved_data_version)
    obj25.sel_index_txt = '5'
    obj25.inc_amp_txt = '0'
    obj25.inc_phase_txt = 'ph'
    obj25.epsilonr_txt = '(1+0j)'
    obj25.mur_txt = '(1+0j)'
    obj25.sigma_txt = '0j'
    obj25.Einit_m_txt = '[0, 0, 0]'
    obj25.port_idx = '1'
    obj25.modemn = 'Coax(TEM)'
    obj26 = obj23.add_node(name = "Port2", cls = EM3D_Port, version=saved_data_version)
    obj26.sel_index_txt = '11'
    obj26.inc_amp_txt = '1'
    obj26.inc_phase_txt = '0'
    obj26.epsilonr_txt = '(1+0j)'
    obj26.mur_txt = '(1+0j)'
    obj26.sigma_txt = '0j'
    obj26.Einit_m_txt = '[0, 0, 0]'
    obj26.port_idx = '2'
    obj26.modemn = 'Coax(TEM)'
    obj27 = obj23.add_node(name = "Port3", cls = EM3D_Port, version=saved_data_version)
    obj27.sel_index_txt = '6'
    obj27.inc_amp_txt = '0'
    obj27.epsilonr_txt = '(1+0j)'
    obj27.mur_txt = '(1+0j)'
    obj27.sigma_txt = '0j'
    obj27.Einit_m_txt = '[0, 0, 0]'
    obj27.port_idx = '3'
    obj27.modemn = 'Coax(MM)'
    obj27.mode_settings = {'Coax(MM)': {'retained': 'TEM TE(1,1) TE(-1,1)', 'excitation': {'TEM': {'power': '0', 'phase': '0.0'}, 'TE(1,1)': {'power': '0', 'phase': '0'}, 'TE(-1,1)': {'power': '0', 'phase': '0'}}, 'candidate_count': None}}
    obj28 = obj23.add_node(name = "Port4", cls = EM3D_Port, version=saved_data_version)
    obj28.sel_index_txt = '12'
    obj28.inc_amp_txt = '0'
    obj28.epsilonr_txt = '(1+0j)'
    obj28.mur_txt = '(1+0j)'
    obj28.sigma_txt = '0j'
    obj28.Einit_m_txt = '[0, 0, 0]'
    obj28.port_idx = '4'
    obj28.modemn = 'Coax(TEM)'
    obj29 = obj23.add_node(name = "Continuity1", cls = EM3D_Continuity, version=saved_data_version)
    obj29.sel_readonly = False
    obj29.sel_index_txt = 'internal_bdr'
    obj30 = obj23.add_node(name = "PortLoad1", cls = EM3D_PortLoad, version=saved_data_version)
    obj30.port_id_txt = '3,4'
    obj30.ext_drive_txt = '1'
    obj30.Einit_m_txt = '[0, 0, 0]'
    obj31 = obj19.add_node(name = "Pair", cls = EM3D_DefPair, version=saved_data_version)
    obj32 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot, version=saved_data_version)
    obj32.sel_index_txt = 'remaining'
    obj33 = obj32.add_node(name = "InitSetting1", cls = InitSetting, version=saved_data_version)
    obj33.sel_index_txt = 'remaining'
    obj33.phys_model = 'EM3D1'
    obj33.init_path = '~/'
    obj33.init_value_txt = '1.0'
    obj34 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot, version=saved_data_version)
    obj35 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot, version=saved_data_version)
    obj35.sel_index_txt = 'remaining'
    obj36 = obj35.add_node(name = "SolveStep1", cls = SolveStep, version=saved_data_version)
    obj37 = obj36.add_node(name = "StdSolver1", cls = StdSolver, version=saved_data_version)
    obj37.assemble_real = True
    obj37.phys_model = 'EM3D1'
    obj37.sel_index_txt = 'remaining'
    obj38 = obj37.add_node(name = "MUMPS1", cls = MUMPS, version=saved_data_version)
    obj38.enabled = False
    obj38.sel_index_txt = 'remaining'
    obj38.log_level = 1
    obj38.use_blr = True
    obj38.icntl14 = '200'
    obj38.use_dist_rhs = False
    obj39 = obj37.add_node(name = "GMRES1", cls = GMRES, version=saved_data_version)
    obj39.enabled = False
    obj39.sel_index_txt = 'remaining'
    obj39.preconditioners = [('E', ['GS', 'None']), ('E_port_1', ['None', 'None']), ('E_port_2', ['None', 'None'])]
    obj39.write_mat = 0
    obj40 = obj37.add_node(name = "Strumpack1", cls = Strumpack, version=saved_data_version)
    obj40.enabled = False
    obj40.log_level = 1
    obj40.gstype = 'Classical'
    obj40.rctol = '1e-6 (default)'
    obj40.actol = '1e-10 (default)'
    obj40.maxiter = '5000 (default)'
    obj40.gmres_restart = '30 (default)'
    obj40.mc64job = '2'
    obj40.cuda_streams = '10 (default)'
    obj40.compression_min_sep_size = '2147483647 (default)'
    obj40.compression_min_front_size = '2147483647 (default)'
    obj40.compression_leaf_size = '2147483647 (default)'
    obj40.separator_ordering_level = '1 (default)'
    obj40.hodlr_butterfly_levels = '100 (default)'
    obj40.compression_rel_tol = '1e-4 (default)'
    obj40.compression_abs_tol = '1e-8 (default)'
    obj40.lossy_precision = '16 (default)'
    obj41 = obj37.add_node(name = "SuperLU1", cls = SuperLU, version=saved_data_version)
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
