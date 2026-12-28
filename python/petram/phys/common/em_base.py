#
#  common routine for EM Physics Modules
#
from petram.phys.phys_model import PhysModule
import numpy as np

import petram.debug as debug
dprint1, dprint2, dprint3 = debug.init_dprints('EMPhysModule')


def incident_amplitude_from_power(power, phase):
    """
    Convert prescribed incident power and phase in degrees to wave amplitude.
    """
    wave = np.asarray(power)*np.exp(1j*np.deg2rad(phase))
    return np.sqrt(np.abs(wave))*np.exp(1j*np.angle(wave))


class EMPhysModule(PhysModule):
    def __init__(self, **kwargs):
        super(EMPhysModule, self).__init__(**kwargs)
        self.freq_txt = "1.0e9"

    def attribute_set(self, v):
        v = super(EMPhysModule, self).attribute_set(v)
        v["freq_txt"] = "1.0e9"
        v["coeffnorm_txt"] = "1.0"
        return v

    def is_complex(self):
        return True

    def get_default_ns(self):
        from petram.phys.phys_const import mu0, epsilon0, q0, c, massu, chargez
        ns = {'mu0': mu0,
              'e0': epsilon0,
              'q0': q0,
              'clight': c,
              'massu': massu,
              'chargez': chargez}
        return ns

    def get_freq_omega(self):
        freq, _void = self.eval_param_expr(self.freq_txt, "freq")
        try:
            _void = float(freq)
        except:
            freq = 1e6
            dprint1("Error, frequency must be a scalr real value")
        return freq, 2.*np.pi*freq

    def panel1_param(self):
        panels = super(EMPhysModule, self).panel1_param()
        panels.extend([self.make_param_panel('freq',  self.freq_txt),
                       self.make_param_panel('row scaling',  self.coeffnorm_txt), ])

        return panels

    def get_panel1_value(self):
        val = super(EMPhysModule, self).get_panel1_value()
        val.extend([self.freq_txt, self.coeffnorm_txt])

        return val

    def import_panel1_value(self, v):
        v = super(EMPhysModule, self).import_panel1_value(v)
        self.freq_txt = str(v[0])
        self.coeffnorm_txt = str(v[1])
        return v[2:]

    def get_coeff_norm(self):
        g = self._global_ns.copy()
        '''
        fname = 'freq' + self.dep_vars_suffix
        f, w = self.get_freq_omega()
        if fname not in g:
            g[fname] = f
        '''
        try:
            norm = float(eval(self.coeffnorm_txt, g))
        except:
            norm = 1.0
            dprint1("Error, Coefficeint normalization be a scalr real value")
        return norm

    def get_fes_for_dep(self, unknown_name, soldict):
        key = unknown_name
        if key not in soldict:
            for saved_name in soldict:
                name, _, mesh_index = saved_name.rpartition('_')
                if name == unknown_name and mesh_index.isdecimal():
                    key = saved_name
                    break
        solution = soldict[key]
        return solution[0], solution[1] if len(solution) > 1 else None

    def add_variables(self, v, name, solr, soli=None):
        from petram.helper.variables import add_constant

        if name == self.dep_vars[0]:
            suffix = self.dep_vars_suffix

            freq, omega = self.get_freq_omega()
            add_constant(v, 'freq', suffix, freq)
            add_constant(v, 'omega', suffix, np.float64(omega))

            norm = self.get_coeff_norm()
            add_constant(v, 'rowscale', suffix, norm)

        return v
