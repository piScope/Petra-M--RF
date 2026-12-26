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
from petram.mesh.mesh_model import MeshFile
from petram.mesh.mesh_model import UniformRefinement
from petram.mfem_model import MFEM_PhysRoot
from petram.phys.em3d.em3d_model import EM3D
from petram.phys.em3d.em3d_model import EM3D_DefDomain
from petram.phys.em3d.em3d_vac import EM3D_Vac
from petram.phys.em3d.em3d_anisotropic import EM3D_Anisotropic
from petram.phys.em3d.em3d_model import EM3D_DefBdry
from petram.phys.em3d.em3d_pec import EM3D_PEC
from petram.phys.em3d.em3d_port import EM3D_Port
from petram.phys.em3d.em3d_model import EM3D_DefPair
from petram.phys.aux_variable import AUX_Variable
from petram.mfem_model import MFEM_InitRoot
from petram.init_model import InitSetting
from petram.mfem_model import MFEM_PostProcessRoot
from petram.mfem_model import MFEM_SolverRoot
from petram.solver.parametric import Parametric
from petram.solver.std_solver_model import StdSolver
from petram.solver.superlu_model import SuperLU
from collections import OrderedDict

def make_model():
    saved_data_version = 1
    obj1 = MFEM_ModelRoot(use_saved_version=saved_data_version)
    obj1.root_path = '/tmp/piscope_shiraiwa/bastet01.pid2151100/.###ifigure_home_shiraiwa_src_TwoPiTest_piscope_projects_em3d_freq_portscan.pfz/proj/model1/mfem'
    obj1.model_path = '/home/shiraiwa/src/TwoPiTest/piscope_projects'
    obj1.pkg_versions = {'petram_rf': '26.12.26', 'petram': '26.12.26', 'petram_dpg': '26.6.29', 'petram_rfp': '26.12.3', 'petram_extra': '26.12.26', 'petram_ds': '1.4.0', 'petram_whp': '25.11.28'}
    obj2 = obj1.add_node(name = "General", cls = MFEM_GeneralRoot, version=saved_data_version)
    obj2.model_source = '/home/shiraiwa/venvs/py313/src/llm_sandbox/Petra-M--RF/examples/em3d_freq_portscan_mm'
    obj2.sel_index_txt = 'remaining'
    obj2.ns_name = "global"
    obj3 = obj1.add_node(name = "Geometry", cls = MFEM_GeomRoot, version=saved_data_version)
    obj3.sel_index_txt = 'remaining'
    obj4 = obj1.add_node(name = "Mesh", cls = MFEM_MeshRoot, version=saved_data_version)
    obj4.sel_index_txt = 'remaining'
    obj5 = obj4.add_node(name = "MeshGroup1", cls = MFEMMesh, version=saved_data_version)
    obj5.sel_index_txt = 'remaining'
    obj6 = obj5.add_node(name = "MeshFile1", cls = MeshFile, version=saved_data_version)
    obj6.sel_index_txt = 'remaining'
    obj6.path = '{model}/../mesh/waveguide.mesh'
    obj6.refine = 1
    obj7 = obj5.add_node(name = "UniformRefinement1", cls = UniformRefinement, version=saved_data_version)
    obj7.enabled = False
    obj7.sel_index_txt = 'remaining'
    obj7.num_refine = '1'
    obj8 = obj1.add_node(name = "Phys", cls = MFEM_PhysRoot, version=saved_data_version)
    obj8.sel_index_txt = 'remaining'
    obj9 = obj8.add_node(name = "EM3D1", cls = EM3D, version=saved_data_version)
    obj9.order_txt = '1'
    obj9.freq_txt = 'freq1'
    obj10 = obj9.add_node(name = "Domain", cls = EM3D_DefDomain, version=saved_data_version)
    obj10.sel_index_txt = 'remaining'
    obj10.epsilonr_txt = array(1.)
    obj10.mur_txt = array(1.)
    obj10.sigma_txt = array(0.)
    obj10.Einit_m_txt = '[0, 0, 0]'
    obj11 = obj10.add_node(name = "Vac1", cls = EM3D_Vac, version=saved_data_version)
    obj11.sel_index_txt = '1'
    obj11.epsilonr_txt = 'one'
    obj11.mur_txt = '1.0'
    obj11.sigma_txt = '0.0'
    obj11.Einit_y_txt = '1'
    obj11.Einit_m_txt = '[0, 0, 0]'
    obj11.use_Einit = True
    obj11.nl_config = [False, {'epsilonr': []}]
    obj12 = obj10.add_node(name = "Anisotropic1", cls = EM3D_Anisotropic, version=saved_data_version)
    obj12.enabled = False
    obj12.sel_index_txt = '1'
    obj12.epsilonr_m_txt = '[[1., 0., 0.],       [0., 1., 0.],       [0., 0., 1.]]'
    obj12.mur_m_txt = '[[1., 0., 0.],       [0., 1., 0.],       [0., 0., 1.]]'
    obj12.sigma_m_txt = '[[0., 0., 0.],       [0., 0., 0.],       [0., 0., 0.]]'
    obj12.Einit_m_txt = '[0, 0, 0]'
    obj13 = obj9.add_node(name = "Boundary", cls = EM3D_DefBdry, version=saved_data_version)
    obj13.sel_index_txt = 'remaining'
    obj13.Einit_m_txt = '[0, 0, 0]'
    obj14 = obj13.add_node(name = "PEC1", cls = EM3D_PEC, version=saved_data_version)
    obj14.sel_index_txt = 'remaining'
    obj14.Einit_m_txt = '[0, 0, 0]'
    obj15 = obj13.add_node(name = "Port1", cls = EM3D_Port, version=saved_data_version)
    obj15.sel_index_txt = '2'
    obj15.inc_phase_txt = 'ph'
    obj15.epsilonr_txt = '(1+0j)'
    obj15.mur_txt = '(1+0j)'
    obj15.sigma_txt = '0j'
    obj15.Einit_m_txt = '[0, 0, 0]'
    obj15.port_idx = '1'
    obj15.modemn = 'Rect(MM)'
    obj15.mode_settings = {'Rect(MM)': {'retained': 'TE(1,0) TE(2,0)', 'excitation': {'TE(1,0)': {'power': '1.0', 'phase': 'ph'}, 'TE(2,0)': {'power': '0', 'phase': '0'}}, 'candidate_count': None}}
    obj16 = obj13.add_node(name = "Port2", cls = EM3D_Port, version=saved_data_version)
    obj16.sel_index_txt = '5'
    obj16.inc_amp_txt = '0.0'
    obj16.epsilonr_txt = '(1+0j)'
    obj16.mur_txt = '(1+0j)'
    obj16.sigma_txt = '0j'
    obj16.Einit_m_txt = '[0, 0, 0]'
    obj16.port_idx = '2'
    obj16.modemn = 'Rect(MM)'
    obj16.mode_settings = {'Rect(MM)': {'retained': 'TE(1,0) TE(2,0)', 'excitation': {'TE(1,0)': {'power': '0.0', 'phase': '0.0'}, 'TE(2,0)': {'power': '0', 'phase': '0'}}, 'candidate_count': None}}
    obj17 = obj9.add_node(name = "Pair", cls = EM3D_DefPair, version=saved_data_version)
    obj18 = obj9.add_node(name = "Variable1", cls = AUX_Variable, version=saved_data_version)
    obj18.sel_index_txt = 'remaining'
    obj18.variable_name = 'PointValue'
    obj18.aux_connection = OrderedDict({0: ('EM3D1', 0)})
    obj18.oprt_diag_txt = '-1'
    obj18.oprt1_0_txt = '=delta(0.0, 0.0, 0.03, direction=[1,0,0])'
    obj18.oprt1_0 = '=delta(0.0, 0.0, 0.03, direction=[1,0,0])'
    obj18.oprt2_0 = ''
    obj18.oprt2_0_txt = ''
    obj19 = obj9.add_node(name = "Variable2", cls = AUX_Variable, version=saved_data_version)
    obj19.sel_index_txt = 'remaining'
    obj19.variable_name = 'PointValue2'
    obj19.aux_connection = OrderedDict({0: ('EM3D1', 0)})
    obj19.oprt_diag_txt = '-1'
    obj19.oprt1_0_txt = '=deltam([0.0, 0.0, 0.03,0.0, 0.0, 0.03], direction=[1,0,0])'
    obj19.oprt1_0 = '=deltam([0.0, 0.0, 0.03,0.0, 0.0, 0.03], direction=[1,0,0])'
    obj19.oprt2_0 = ''
    obj19.oprt2_0_txt = ''
    obj20 = obj9.add_node(name = "Variable3", cls = AUX_Variable, version=saved_data_version)
    obj20.sel_index_txt = 'remaining'
    obj20.variable_name = 'PointValue3'
    obj20.aux_connection = OrderedDict({0: ('EM3D1', 0)})
    obj20.oprt_diag_txt = '-1'
    obj20.oprt1_0_txt = '=deltam([0.0, 0.0, 0.03,0.0, 0.0, 0.03], direction=[1,0,0, 0,1,0])'
    obj20.oprt1_0 = '=deltam([0.0, 0.0, 0.03,0.0, 0.0, 0.03], direction=[1,0,0, 0,1,0])'
    obj20.oprt2_0 = ''
    obj20.oprt2_0_txt = ''
    obj21 = obj1.add_node(name = "InitialValue", cls = MFEM_InitRoot, version=saved_data_version)
    obj21.sel_index_txt = 'remaining'
    obj22 = obj21.add_node(name = "InitSetting1", cls = InitSetting, version=saved_data_version)
    obj22.sel_index_txt = 'remaining'
    obj22.phys_model = 'EM3D1'
    obj22.init_path = '~/'
    obj22.init_value_txt = '1.0'
    obj23 = obj1.add_node(name = "PostProcess", cls = MFEM_PostProcessRoot, version=saved_data_version)
    obj24 = obj1.add_node(name = "Solver", cls = MFEM_SolverRoot, version=saved_data_version)
    obj24.sel_index_txt = 'remaining'
    obj25 = obj24.add_node(name = "Parametric1", cls = Parametric, version=saved_data_version)
    obj25.scanner = 'Scan("freq1", start=3e9, stop=5e9,  nstep=3)'
    obj26 = obj25.add_node(name = "Parametric1", cls = Parametric, version=saved_data_version)
    obj26.assembly_method = 1
    obj26.scanner = 'PortScan([1,2])'
    obj27 = obj26.add_node(name = "Stationary1", cls = StdSolver, version=saved_data_version)
    obj27.phys_model = 'EM3D1'
    obj28 = obj27.add_node(name = "SuperLU1", cls = SuperLU, version=saved_data_version)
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