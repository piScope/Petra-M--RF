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
from petram.mfem_model import MFEM_MeshRoot
from petram.mesh.gmsh_mesh_model import GmshMesh
from petram.mesh.gmsh_mesh_actions import FreeEdge
from petram.mesh.gmsh_mesh_actions import FreeFace
from petram.mesh.gmsh_mesh_actions import FreeVolume
from petram.mesh.mesh_model import MFEMMesh
from petram.mesh.mesh_model import MeshFile
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.em3d.em3d_model import EM3D
from petram.phys.em3d.em3d_model import EM3D_DefDomain
from petram.phys.em3d.em3d_vac import EM3D_Vac
from petram.phys.em3d.em3d_div import EM3D_Div
from petram.phys.em3d.em3d_model import EM3D_DefBdry
from petram.phys.em3d.em3d_port import EM3D_Port
from petram.phys.em3d.em3d_pec import EM3D_PEC
from petram.phys.em3d.em3d_model import EM3D_DefPair
from petram.mfem_model import MFEM_InitRoot
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.solver_model import SolveStep
from petram.solver.std_solver_model import StdSolver
from petram.solver.mumps_model import MUMPS
from petram.solver.superlu_model import SuperLU
from collections import OrderedDict

def make_model():
    obj1 = MFEM_ModelRoot()
    obj1.root_path = '/tmp/piscope_shiraiwa/bastet01.pid1422426/.###ifigure_home_shiraiwa_src_TwoPiTest_piscope_projects_em3d_coax2.pfz/proj/model1/mfem'
    obj1.model_path = '/home/shiraiwa/src/TwoPiTest/piscope_projects'
    obj1.pkg_versions = {'petram': '26.12.7', 'petram_rf': '26.12.7', 'petram_extraphysnumba': '25.11.28', 'petram_extraphys': '25.11.28', 'petram_dpg': '26.6.29', 'petram_rfp': '26.12.3', 'petram_ds': '1.4.0', 'petram_whp': '25.11.28'}
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot)
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot)
    obj4 = obj3.add_node(name = "OCCSequence1", cls = OCCGeom)
    obj4.geom_finalized = True
    obj4.geom_timestamp = 'Tue Dec  8 07:28:27 2026'
    obj4.maxthreads = 2
    obj5 = obj4.add_node(name = "Circle1", cls = CircleOCC)
    obj5.center_m_txt = '[0, 0, 0]'
    obj5.ax1_m_txt = '[1, 0, 0]'
    obj5.ax2_m_txt = '[0, 1, 0]'
    obj5.radius_txt = '0.15'
    obj5.num_points_txt = '3'
    obj6 = obj4.add_node(name = "Circle2", cls = CircleOCC)
    obj6.center_m_txt = '[0, 0, 0]'
    obj6.ax1_m_txt = '[1, 0, 0]'
    obj6.ax2_m_txt = '[0, 1, 0]'
    obj6.radius_txt = '0.05'
    obj6.num_points_txt = '2'
    obj7 = obj4.add_node(name = "Difference1", cls = Difference)
    obj7.objplus_txt = 'ps1'
    obj7.objminus_txt = 'ps2'
    obj8 = obj4.add_node(name = "Extrude1", cls = Extrude)
    obj8.ex_target_txt = 'diff1'
    obj8.taxis_m_txt = '[0, 0, 1]'
    obj9 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot)
    obj10 = obj9.add_node(name = "GmshMesh1", cls = GmshMesh)
    obj10.geom_group = 'OCCSequence1'
    obj10.use_ho = True
    obj10.geom_timestamp = 'Tue Dec  8 07:28:27 2026'
    obj10.clmax_txt = '0.2744998993628582'
    obj10.clmin_txt = '0.09382348061278636'
    obj11 = obj10.add_node(name = "FreeEdge1", cls = FreeEdge)
    obj11.enabled = False
    obj11.clmax_txt = '0.05'
    obj11.clmin_txt = '0.05'
    obj12 = obj10.add_node(name = "FreeFace1", cls = FreeFace)
    obj12.enabled = False
    obj12.geom_id_txt = '7'
    obj12.clmax_txt = '0.2'
    obj12.clmin_txt = '0.1'
    obj12.resolution_txt = '5'
    obj12.growth_txt = '1.0'
    obj13 = obj10.add_node(name = "FreeVolume1", cls = FreeVolume)
    obj13.geom_id_txt = '1'
    obj13.clmax_txt = '0.08'
    obj13.clmin_txt = '0.08'
    obj13.resolution_txt = '4'
    obj13.growth_txt = '3'
    obj14 = obj9.add_node(name = "MeshGroup1", cls = MFEMMesh)
    obj15 = obj14.add_node(name = "MeshFile1", cls = MeshFile)
    obj15.refine = 1
    obj16 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot)
    obj17 = obj16.add_node(name = "EM3D1", cls = EM3D)
    obj17.order_txt = '2'
    obj17.freq_txt = '1e7'
    obj18 = obj17.add_node(name = "Domain", cls = EM3D_DefDomain)
    obj18.Einit_m_txt = '[0, 0, 0]'
    obj19 = obj18.add_node(name = "Vac1", cls = EM3D_Vac)
    obj19.sel_index_txt = 'all'
    obj19.epsilonr_txt = '(1+0j)'
    obj19.mur_txt = '(1+0j)'
    obj19.sigma_txt = '0j'
    obj19.Einit_m_txt = '[0, 0, 0]'
    obj20 = obj18.add_node(name = "Div1", cls = EM3D_Div)
    obj20.enabled = False
    obj20.sel_index_txt = 'all'
    obj20.essential_bdr = ''
    obj21 = obj17.add_node(name = "Boundary", cls = EM3D_DefBdry)
    obj21.Einit_m_txt = '[0, 0, 0]'
    obj22 = obj21.add_node(name = "Port1", cls = EM3D_Port)
    obj22.sel_index_txt = '6'
    obj22.epsilonr_txt = '(1+0j)'
    obj22.mur_txt = '(1+0j)'
    obj22.Einit_m_txt = '[0, 0, 0]'
    obj22.port_idx = '1'
    obj22.mode = 'Coax(TEM)'
    obj23 = obj21.add_node(name = "Port2", cls = EM3D_Port)
    obj23.sel_index_txt = '7'
    obj23.inc_amp_txt = '0.0'
    obj23.epsilonr_txt = '(1+0j)'
    obj23.mur_txt = '(1+0j)'
    obj23.Einit_m_txt = '[0, 0, 0]'
    obj23.port_idx = '2'
    obj23.mode = 'Coax(TEM)'
    obj24 = obj21.add_node(name = "PEC1", cls = EM3D_PEC)
    obj24.sel_index_txt = 'remaining'
    obj24.Einit_m_txt = '[0, 0, 0]'
    obj25 = obj17.add_node(name = "Pair", cls = EM3D_DefPair)
    obj26 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot)
    obj27 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot)
    obj28 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot)
    obj29 = obj28.add_node(name = "SolveStep1", cls = SolveStep)
    obj30 = obj29.add_node(name = "StdSolver1", cls = StdSolver)
    obj30.phys_model = 'EM3D1'
    obj31 = obj30.add_node(name = "MUMPS1", cls = MUMPS)
    obj31.enabled = False
    obj31.log_level = 1
    obj31.icntl14 = '40'
    obj31.use_dist_rhs = False
    obj32 = obj30.add_node(name = "SuperLU1", cls = SuperLU)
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