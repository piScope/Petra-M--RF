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
from petram.geom.geom_primitives import Rect
from petram.geom.geom_primitives import Extrude
from petram.mfem_model import MFEM_MeshRoot
from petram.mesh.mesh_model import MFEMMesh
from petram.mesh.mesh_model import MeshFile
from petram.mesh.gmsh_mesh_model import GmshMesh
from petram.mesh.gmsh_mesh_actions import FreeVolume
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.em3d.em3d_model import EM3D
from petram.phys.em3d.em3d_model import EM3D_DefDomain
from petram.phys.em3d.em3d_vac import EM3D_Vac
from petram.phys.em3d.em3d_anisotropic import EM3D_Anisotropic
from petram.phys.em3d.em3d_model import EM3D_DefBdry
from petram.phys.em3d.em3d_pec import EM3D_PEC
from petram.phys.em3d.em3d_portarray import EM3D_PortArray
from petram.phys.em3d.em3d_model import EM3D_DefPair
from petram.phys.aux_variable import AUX_Variable
from petram.mfem_model import MFEM_InitRoot
from petram.init_model import InitSetting
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.parametric import Parametric
from petram.solver.std_solver_model import StdSolver
from petram.solver.mumps_model import MUMPS
from petram.solver.solver_model import SolveStep
from collections import OrderedDict

def make_model():
    saved_data_version = 1
    obj1 = MFEM_ModelRoot(use_saved_version=saved_data_version)
    obj1.root_path = '/tmp/piscope_shiraiwa/bastet01.pid1561513/.###ifigure_home_shiraiwa_src_TwoPiTest_piscope_projects_em3d_TEwg13.pfz/proj/model1/mfem'
    obj1.model_path = '/home/shiraiwa/src/TwoPiTest/piscope_projects'
    obj1.pkg_versions = {'petram_dpg': '26.6.29', 'petram_extra': '26.12.25', 'petram_rfp': '26.12.3', 'petram_rf': '26.12.9', 'petram_ds': '1.4.0', 'petram': '26.12.9', 'petram_whp': '25.11.28'}
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot, version=saved_data_version)
    obj2.mesh_gen = 'GmshMesh1'
    obj2.geom_gen = 'CADSequence1'
    obj2.model_source = '/home/shiraiwa/venvs/py313/src/llm_sandbox/Petra-M--RF/examples/em3d_portarray'
    obj2.sel_index_txt = 'remaining'
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot, version=saved_data_version)
    obj3.sel_index_txt = 'remaining'
    obj4 = obj3.add_node(name = "CADSequence1", cls = OCCGeom, version=saved_data_version)
    obj4.geom_finalized = True
    obj4.geom_timestamp = 'Fri Dec 25 18:20:23 2026'
    obj4.maxthreads = 2
    obj5 = obj4.add_node(name = "Rect1", cls = Rect, version=saved_data_version)
    obj5.edge1_x_txt = '0.005'
    obj5.edge2_y_txt = '0'
    obj5.edge2_z_txt = '0.05'
    obj6 = obj4.add_node(name = "Rect2", cls = Rect, version=saved_data_version)
    obj6.corner_x_txt = '0.03'
    obj6.edge1_x_txt = '0.005'
    obj6.edge2_y_txt = '0'
    obj6.edge2_z_txt = '0.05'
    obj7 = obj4.add_node(name = "Extrude1", cls = Extrude, version=saved_data_version)
    obj7.ex_target_txt = 'f1, f2'
    obj7.taxis_y_txt = '1'
    obj7.taxis_z_txt = '0'
    obj7.exlen_txt = '0.2'
    obj8 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot, version=saved_data_version)
    obj8.sel_index_txt = 'remaining'
    obj9 = obj8.add_node(name = "MeshGroup1", cls = MFEMMesh, version=saved_data_version)
    obj9.sel_index_txt = 'remaining'
    obj10 = obj9.add_node(name = "MeshFile2", cls = MeshFile, version=saved_data_version)
    obj10.sel_index_txt = 'remaining'
    obj10.refine = 1
    obj11 = obj8.add_node(name = "GmshMesh1", cls = GmshMesh, version=saved_data_version)
    obj11.geom_group = 'CADSequence1'
    obj11.geom_timestamp = 'Fri Dec 25 18:20:23 2026'
    obj12 = obj11.add_node(name = "FreeVolume1", cls = FreeVolume, version=saved_data_version)
    obj12.clmax_txt = '0.02'
    obj12.clmin_txt = '0.01'
    obj12.resolution_txt = '5'
    obj12.growth_txt = '1.0'
    obj13 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot, version=saved_data_version)
    obj13.sel_index_txt = 'remaining'
    obj14 = obj13.add_node(name = "EM3D1", cls = EM3D, version=saved_data_version)
    obj14.order_txt = '2'
    obj14.freq_txt = '5000000000.0'
    obj15 = obj14.add_node(name = "Domain", cls = EM3D_DefDomain, version=saved_data_version)
    obj15.sel_index_txt = 'remaining'
    obj15.epsilonr_txt = array(1.)
    obj15.mur_txt = array(1.)
    obj15.sigma_txt = array(0.)
    obj15.Einit_m_txt = '[0, 0, 0]'
    obj16 = obj15.add_node(name = "Vac1", cls = EM3D_Vac, version=saved_data_version)
    obj16.sel_index_txt = '1'
    obj16.epsilonr_txt = 'one'
    obj16.mur_txt = '1.0'
    obj16.sigma_txt = '=test*0'
    obj16.Einit_y_txt = '1'
    obj16.Einit_m_txt = '[0, 0, 0]'
    obj16.use_Einit = True
    obj16.nl_config = [False, {'epsilonr': []}]
    obj17 = obj15.add_node(name = "Anisotropic1", cls = EM3D_Anisotropic, version=saved_data_version)
    obj17.enabled = False
    obj17.sel_index_txt = '1'
    obj17.epsilonr_m_txt = '[[1., 0., 0.],       [0., 1., 0.],       [0., 0., 1.]]'
    obj17.mur_m_txt = '[[1., 0., 0.],       [0., 1., 0.],       [0., 0., 1.]]'
    obj17.sigma_m_txt = '[[0., 0., 0.],       [0., 0., 0.],       [0., 0., 0.]]'
    obj17.Einit_m_txt = '[0, 0, 0]'
    obj18 = obj14.add_node(name = "Boundary", cls = EM3D_DefBdry, version=saved_data_version)
    obj18.sel_index_txt = 'remaining'
    obj18.Einit_m_txt = '[0, 0, 0]'
    obj19 = obj18.add_node(name = "PEC1", cls = EM3D_PEC, version=saved_data_version)
    obj19.sel_index_txt = 'remaining'
    obj19.Einit_m_txt = '[0, 0, 0]'
    obj20 = obj18.add_node(name = "PortArray1", cls = EM3D_PortArray, version=saved_data_version)
    obj20.sel_index_txt = '5, 11'
    obj20.inc_amp_txt = '1,0'
    obj20.inc_dphase_txt = '90'
    obj20.epsilonr_txt = '(1+0j)'
    obj20.mur_txt = '(1+0j)'
    obj20.Einit_m_txt = '[0, 0, 0]'
    obj20.port_idx = '1'
    obj21 = obj18.add_node(name = "PortArray2", cls = EM3D_PortArray, version=saved_data_version)
    obj21.sel_index_txt = '6, 12'
    obj21.inc_amp_txt = '0, 1'
    obj21.inc_dphase_txt = '90'
    obj21.epsilonr_txt = '(1+0j)'
    obj21.mur_txt = '(1+0j)'
    obj21.Einit_m_txt = '[0, 0, 0]'
    obj21.port_idx = '2'
    obj22 = obj14.add_node(name = "Pair", cls = EM3D_DefPair, version=saved_data_version)
    obj23 = obj14.add_node(name = "Variable1", cls = AUX_Variable, version=saved_data_version)
    obj23.sel_index_txt = 'remaining'
    obj23.variable_name = 'PointValue'
    obj23.aux_connection = OrderedDict({0: ('EM3D1', 0)})
    obj23.oprt_diag_txt = '-1'
    obj23.oprt1_0_txt = '=delta(0.0, 0.0, 0.03, direction=[1,0,0])'
    obj23.oprt1_0 = '=delta(0.0, 0.0, 0.03, direction=[1,0,0])'
    obj23.oprt2_0 = ''
    obj23.oprt2_0_txt = ''
    obj24 = obj14.add_node(name = "Variable2", cls = AUX_Variable, version=saved_data_version)
    obj24.sel_index_txt = 'remaining'
    obj24.variable_name = 'PointValue2'
    obj24.aux_connection = OrderedDict({0: ('EM3D1', 0)})
    obj24.oprt_diag_txt = '-1'
    obj24.oprt1_0_txt = '=deltam([0.0, 0.0, 0.03,0.0, 0.0, 0.03], direction=[1,0,0])'
    obj24.oprt1_0 = '=deltam([0.0, 0.0, 0.03,0.0, 0.0, 0.03], direction=[1,0,0])'
    obj24.oprt2_0 = ''
    obj24.oprt2_0_txt = ''
    obj25 = obj14.add_node(name = "Variable3", cls = AUX_Variable, version=saved_data_version)
    obj25.sel_index_txt = 'remaining'
    obj25.variable_name = 'PointValue3'
    obj25.aux_connection = OrderedDict({0: ('EM3D1', 0)})
    obj25.oprt_diag_txt = '-1'
    obj25.oprt1_0_txt = '=deltam([0.0, 0.0, 0.03,0.0, 0.0, 0.03], direction=[1,0,0, 0,1,0])'
    obj25.oprt1_0 = '=deltam([0.0, 0.0, 0.03,0.0, 0.0, 0.03], direction=[1,0,0, 0,1,0])'
    obj25.oprt2_0 = ''
    obj25.oprt2_0_txt = ''
    obj26 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot, version=saved_data_version)
    obj26.sel_index_txt = 'remaining'
    obj27 = obj26.add_node(name = "InitSetting1", cls = InitSetting, version=saved_data_version)
    obj27.sel_index_txt = 'remaining'
    obj27.phys_model = 'EM3D1'
    obj27.init_path = '~/'
    obj27.init_value_txt = '1.0'
    obj28 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot, version=saved_data_version)
    obj29 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot, version=saved_data_version)
    obj29.sel_index_txt = 'remaining'
    obj30 = obj29.add_node(name = "Parametric1", cls = Parametric, version=saved_data_version)
    obj30.enabled = False
    obj30.scanner = 'PortScan([1,2])'
    obj31 = obj30.add_node(name = "StdSolver1", cls = StdSolver, version=saved_data_version)
    obj31.phys_model = 'EM3D1'
    obj32 = obj31.add_node(name = "MUMPS1", cls = MUMPS, version=saved_data_version)
    obj32.use_dist_rhs = False
    obj33 = obj29.add_node(name = "SolveStep1", cls = SolveStep, version=saved_data_version)
    obj33.use_geom_gen = True
    obj33.use_mesh_gen = True
    obj34 = obj33.add_node(name = "StdSolver1", cls = StdSolver, version=saved_data_version)
    obj34.phys_model = 'EM3D1'
    obj35 = obj34.add_node(name = "MUMPS1", cls = MUMPS, version=saved_data_version)
    obj35.use_dist_rhs = False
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