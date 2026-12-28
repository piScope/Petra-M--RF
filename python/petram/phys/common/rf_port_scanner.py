from petram.mfem_config import use_parallel
from numbers import Number, Real
import os
import numpy as np

from petram.solver.parametric_scanner import DefaultParametricScanner
import petram.debug as debug
dprint1, dprint2, dprint3 = debug.init_dprints('PortScanner')
dprint0 = debug.regular_print('PortScanner', True)
format_memory_usage = debug.format_memory_usage

if use_parallel:
    from mpi4py import MPI
    num_proc = MPI.COMM_WORLD.size
    myid = MPI.COMM_WORLD.rank
    smyid = '.'+'{:0>6d}'.format(myid)
    from mfem.common.mpi_debug import nicePrint
else:
    myid = 0
    smyid = ''


_MISSING = object()


class PortScanner(DefaultParametricScanner):
    """
    Scan port excitation amplitudes and collect the scattering matrix.

    PortScan([1,2,3], phys='first')
    PortScan([1,2,3], phys='EM3D1')
    PortScan(convention="jwt")  # scan all ports and store S for exp(+j omega t)

    The default convention, "-jwt", stores S in the solver's convention.
    The convention applies only to the collected S-matrix.
    Each case drives one channel at unit amplitude and zero phase.
    The original drive settings are restored after the sweep.
    For EM3D and EM2Da, propagating_only=True filters the reported matrix after
    driving every retained channel. The S-matrix channel order is saved
    in solmetadata_<probe>_channels.txt.
    """

    def __init__(self, *args, **kwargs):
        amplitude = kwargs.pop("amplitude", 1)
        phase = kwargs.pop("phase", 0)
        if (not isinstance(amplitude, Number) or amplitude != 1
                or not isinstance(phase, Real) or phase != 0):
            raise ValueError("PortScan uses unit amplitude and zero phase.")
        self.phys_name = kwargs.pop("phys", 'first')
        self.smat_name = kwargs.pop("probe", 'Smat')
        self.convention = kwargs.pop("convention", "-jwt")
        if self.convention not in ("jwt", "-jwt"):
            raise ValueError('PortScan convention must be "jwt" or "-jwt".')
        self.propagating_only = kwargs.pop("propagating_only", False)

        if len(args) == 0:
            self._names = None
            self.port = 'all'
            data = []
        else:
            self.port = [str(x) for x in args[0]]
            data = list(range(len(self.port)))
            names = [str(x) for x in self.port]
            self._names = ["ports_"+"_".join(names)]

        self.smat = None
        self.Smat_channels = ()
        self._channels = []
        self._multimode = False
        self._saved_drives = {}
        DefaultParametricScanner.__init__(self, data=data)

    def get_probes(self):
        return [self.smat_name]

    def format_data(self, data):
        if self._channels:
            return self._channels[data][2]
        return "port "+self.port[data]

    def set_data_from_model(self, root):
        from petram.phys.em3d.em3d_port import EM3D_Port
        from petram.phys.em3d.em3d_portarray import EM3D_PortArray
        #from petram.phys.em2d.em2d_port import EM2D_Port
        from petram.phys.em2da.em2da_port import EM2Da_Port
        from petram.phys.em1d.em1d_port import EM1D_Port

        self._channels = []
        self._multimode = False
        phys_root = root['Phys']

        if self._names is None:  # automatic scan of all ports in first EM model
            iports = []
            for phys in phys_root:
                if self.phys_name != 'first' and phys != self.phys_name:
                    continue
                found = False
                for obj in phys_root[phys].walk():
                    if not obj.enabled:
                        continue
                    if (isinstance(obj, EM3D_Port) or
                        isinstance(obj, EM2Da_Port) or
                        isinstance(obj, EM1D_Port)):

                        iports.append(str(obj.port_idx))
                        found = True
                    elif isinstance(obj, EM3D_PortArray):
                        for i in range(len(obj.sel_index)):
                            iports.append(str(obj.port_idx) + '_' + str(i+1))
                        found = True
                if found:
                    self.phys_name = phys
                    dprint1("Scanned all ports in " + phys)
                    break
            self.port = sorted(iports, key=lambda port: tuple(map(int, port.split('_'))))
            self._names = ["ports_" + "_".join(self.port)]
            data = list(range(len(self.port)))

            self.set_data(data)

        elif self.phys_name == 'first':  # set phys_name to first EM model
            for phys in phys_root:
                found = False
                for obj in phys_root[phys].walk():
                    if not obj.enabled:
                        continue
                    if (isinstance(obj, EM3D_Port) or
                        isinstance(obj, EM2Da_Port) or
                        isinstance(obj, EM1D_Port) or
                        isinstance(obj, EM3D_PortArray)):
                        found = True
                if found:
                    self.phys_name = phys
                    break
        dprint1("Port scanner is used for :" + self.phys_name)
        if self.phys_name == 'first':
            return

        modal_ports = {}
        for obj in phys_root[self.phys_name].walk():
            if isinstance(obj, (EM3D_Port, EM2Da_Port)) and obj.enabled:
                port_id = str(obj.port_idx)
                if port_id in self.port and port_id in modal_ports:
                    raise ValueError(f'PortScan found more than one active port with ID {port_id}.')
                modal_ports[port_id] = obj

        if self.port and all(port_id in modal_ports for port_id in self.port):
            if len(set(self.port)) != len(self.port):
                raise ValueError('PortScan requires distinct port IDs.')
            for port_id in self.port:
                port = modal_ports[port_id]
                if isinstance(port, EM3D_Port) and port.fixed_total_field:
                    raise ValueError(f'{port.fullpath()}: PortScan requires an outgoing port variable.')
                names = port.get_probes()
                self._channels.extend((port, index, name)
                                      for index, name in enumerate(names))
                self._multimode = self._multimode or len(names) > 1
            self.set_data(list(range(len(self._channels))))

        elif self.port and any(isinstance(port, EM2Da_Port)
                               for port in modal_ports.values()):
            missing = ', '.join(port_id for port_id in self.port if port_id not in modal_ports)
            raise ValueError(f'PortScan found no active EM2Da port with ID(s) {missing}.')
        elif any(modal_ports[port_id].extra_names_len() > 1
                 for port_id in self.port if port_id in modal_ports):
            raise ValueError('A multimode PortScan requires a list of EM3D port IDs.')

    def __iter__(self):
        if self.propagating_only and not self._channels:
            raise ValueError('PortScan(propagating_only=True) requires EM3D or EM2Da ports.')
        super().__iter__()
        try:
            for _ in range(len(self)):
                yield next(self)
        finally:
            for port, settings in self._saved_drives.values():
                for name, value in settings.items():
                    if value is _MISSING:
                        vars(port).pop(name, None)
                    else:
                        setattr(port, name, value)
            self._saved_drives.clear()

    def _save_drive(self, port, *attributes):
        key = id(port)
        if key in self._saved_drives:
            return False
        settings = {name: getattr(port, name, _MISSING) for name in attributes}
        self._saved_drives[key] = (port, settings)
        return True

    def apply_param(self, data):
        from petram.phys.em3d.em3d_port import EM3D_Port
        from petram.phys.em3d.em3d_portarray import EM3D_PortArray
        #from petram.phys.em2d.em2d_port import EM2D_Port
        from petram.phys.em2da.em2da_port import EM2Da_Port
        from petram.phys.em1d.em1d_port import EM1D_Port

        dprint1("Port Scanner: Port Amplitude: " + str(data))

        if self._channels:
            selected_port, mode_index, _ = self._channels[data]
            port_id = str(selected_port.port_idx)
        else:
            selected_port, mode_index = None, 0
            port_id = self.port[data]

        for phys in self.target_phys:
            if phys.name() != self.phys_name:
                continue

            for obj in phys.walk():
                if not obj.enabled:
                    continue

                if isinstance(obj, (EM3D_Port, EM2Da_Port)):
                    selected = obj is selected_port if self._channels else port_id == str(obj.port_idx)
                    attributes = ('inc_amp_txt', 'inc_phase_txt', 'inc_amp',
                                  'inc_phase', 'mode_settings')
                    if isinstance(obj, EM2Da_Port):
                        attributes += ('sinusoidal_power_input',)
                    if self._save_drive(obj, *attributes):
                        obj.mode_settings = obj.mode_settings.copy()
                    obj.set_scan_excitation(1. if selected else 0.,
                                            0. if selected else None,
                                            mode_index=mode_index if selected else 0)

                elif isinstance(obj, EM1D_Port):
                    self._save_drive(obj, 'inc_amp_y_txt', 'inc_amp_z_txt',
                                     'use_m_inc_amp', 'inc_phase_txt', 'inc_amp_y',
                                     'inc_amp_z', 'inc_amp_m', 'inc_amp', 'inc_phase')
                    obj.use_m_inc_amp = False
                    obj.inc_amp_y_txt = '1.0' if port_id == str(obj.port_idx) else '0.0'
                    obj.inc_amp_z_txt = '0.0'
                    obj.inc_phase_txt = '0.0'

                elif isinstance(obj, EM3D_PortArray):
                    self._save_drive(obj, 'inc_amp_txt', 'inc_phase_txt',
                                     'inc_amp', 'inc_phase')
                    obj.inc_phase_txt = '0.0'
                    dd = [0.0]*len(obj.sel_index)
                    for i in range(len(obj.sel_index)):
                        n = str(obj.port_idx) + '_' + str(i+1)
                        if port_id == n and selected_port is None:
                            dd[i] = 1.0
                    obj.inc_amp_txt = ','.join([str(x) for x in dd])
                    dprint1("Port Scanner: Setting port:",
                            obj, "=", obj.inc_amp_txt)

    @property
    def names(self):
        '''
        suposed to return parameternames
        '''
        return self._names

    def collect_probe_signals(self, engine, dirs):
        from petram.phys.em3d.em3d_port import EM3D_Port
        from petram.phys.em3d.em3d_portarray import EM3D_PortArray
        from petram.phys.em1d.em1d_port import EM1D_Port

        pnames = []
        for phys in self.target_phys:
            if phys.name() != self.phys_name:
                continue

            file_suffix = phys.dep_vars_suffix
            if self._channels:
                pnames = [(int(port.port_idx), name) for port, _, name in self._channels]
                break

            for obj in phys.walk():
                if isinstance(obj, (EM3D_Port, EM1D_Port)):
                    # Legacy scans have one probe per port.
                    pnames.append((int(obj.port_idx), obj.get_probes()[0]))

                elif isinstance(obj, EM3D_PortArray):
                    dprint1("Smatrix collection is not supported for PortArray")

        if not self._channels:
            pnames.sort()
        if self.propagating_only:
            active = [i for i, (port, index, _) in enumerate(self._channels)
                      if port._propagating_modes[index]]
            if not active:
                raise ValueError('PortScan found no propagating channels on the selected ports.')
            pnames = [pnames[i] for i in active]
        ports = [port_id for port_id, _ in pnames]
        pnames = [name for _, name in pnames]

        from petram.sol.probe import list_probes, load_probe,  Probe

        od = os.getcwd()
        filenames, probenames = list_probes(od)

        files = dict(zip(probenames, filenames))
        if self.propagating_only:
            missing = [name for name in pnames if name+smyid not in files] if myid == 0 else None
            if use_parallel:
                missing = MPI.COMM_WORLD.bcast(missing)
            if missing:
                raise ValueError('PortScan missing outgoing probes: ' + ', '.join(missing))
        smat = []
        for p in pnames:
            if p+smyid not in files:
                # myid != 0 does not have data.
                continue
            f = files[p+smyid]
            xdata, ydata = load_probe(f)
            smat.append(ydata)

        if len(smat) != 0:
            smat = np.vstack(smat)
            if self.propagating_only:
                smat = smat[:, active]
            if self.convention == "jwt":
                smat = smat.conjugate()
            multimode = self._multimode
            matrix_name = self.smat_name + file_suffix
            p = Probe(matrix_name, xnames=["channels" if multimode else "ports"])
            rows = range(len(ports)) if multimode else ports
            for idx, item in zip(rows, smat):
                p.append_value(item, t=idx)
            p.write_file()
            if myid == 0 and self._channels:
                with open(f'solmetadata_{matrix_name}_channels.txt', 'w') as stream:
                    for i, name in enumerate(pnames):
                        stream.write(f'{i} : {name}\n')

            # store Smatrix to _variables
            from petram.helper.variables import Constant
            engine.model._variables[matrix_name] = Constant(smat)

        if use_parallel:
            from petram.helper.mpi_recipes import scatter_vector
            if myid == 0:
                s = np.array(smat.shape, dtype=np.int32)
                tmp = smat.flatten().astype(np.complex128)
            else:
                s = None
                tmp = None

            s = MPI.COMM_WORLD.bcast(s)
            tmp = MPI.COMM_WORLD.bcast(tmp)
            smat = tmp.reshape(s)

        # store this so that we can access this from sanner in global_ns
        self.Smat = smat
        self.Smat_channels = tuple(pnames)


PortScan = PortScanner
