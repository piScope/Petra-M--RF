"""
Mode-candidate data and enumeration shared by port controls and analysis.
"""
from dataclasses import dataclass
from math import isclose, pi


@dataclass(frozen=True)
class PortModeCandidate:
    """
    A stable mode identifier and optional analytically computed propagation data.

    Propagating is the lossless-reference classification, supplied by the
    catalog rather than inferred from the complex propagation constant.
    Forward_fraction is the real part of the unit-magnitude complex power.
    """

    label: str
    beta: complex | None = None
    propagating: bool | None = None
    forward_fraction: float | None = None

    @property
    def at_cutoff(self):
        """
        Identify exact cutoff, where normalized profiles are unsupported.
        """
        return self.beta is not None and self.beta == 0

    @property
    def wavelength(self):
        """
        Return normal phase wavelength, or None without a phase advance.
        """
        return 2*pi/abs(self.beta.real) if self.beta is not None and self.beta.real != 0 else None

    @property
    def decay_length(self):
        """
        Return outward amplitude decay length, or None without attenuation.
        """
        return 1/self.beta.imag if self.beta is not None and self.beta.imag > 0 else None


def is_zero_power(expression):
    """
    Recognize literal zero; unresolved expressions may prescribe excitation.
    """
    try:
        return complex(expression) == 0
    except ValueError:
        return False


def parse_mode_label(label):
    """
    Decode an internal whitespace-free retained-mode identifier.
    """
    import re
    from .common import PortMode

    if label == 'TEM':
        return PortMode('TEM', 0, 0)
    match = re.fullmatch(r'(TE|TM)\((-?\d+),(-?\d+)\)', label)
    if match is None:
        raise ValueError(f'Invalid port mode identifier: {label}')
    family, m, n = match.groups()
    return PortMode(family, int(m), int(n))


def _cutoff_function(geometry, parameters):
    """
    Bind the aperture dimensions and external conditions to its cutoff helper.
    """
    from functools import partial
    from . import circular, coax, parallel_plate, rectangular

    a, b = geometry.a, geometry.b
    if geometry.kind == 'rect':
        return partial(rectangular.cutoff_wavenumber, a=a, b=b)
    if geometry.kind == 'circular':
        return partial(circular.cutoff_wavenumber, radius=a)
    if geometry.kind == 'coax':
        return partial(coax.cutoff_wavenumber, a=a, b=b)
    if geometry.kind == 'plate':
        return partial(parallel_plate.cutoff_wavenumber, period=a, gap=b,
                       floquet_phase=parameters.floquet_phase)
    raise NotImplementedError(f'Unsupported port aperture: {geometry.kind}')


def _candidate_factory(parameters):
    """
    Prepare the shared material factors for candidate classification.
    """
    from math import isfinite
    from .common import material_parameters, modal_admittance, outgoing_beta

    omega = parameters.omega
    epsilon, mu = material_parameters(omega, parameters.epsilonr,
                                      parameters.mur, parameters.sigma)
    actual_k2 = omega**2*mu*epsilon
    reference_k2 = omega**2*epsilon.real*mu.real

    def candidate(label, kc):
        beta = 0j if actual_k2 == kc**2 else outgoing_beta(omega, epsilon, mu, kc)
        if not isfinite(beta.real) or not isfinite(beta.imag):
            raise ValueError(f'{label}: the calculated propagation constant is not finite.')
        fraction = None
        if beta != 0:
            admittance = modal_admittance(parse_mode_label(label).family, omega, epsilon, mu, beta)
            if admittance != 0:
                fraction = float((admittance/abs(admittance)).real)
        return PortModeCandidate(label, complex(beta), bool(reference_k2 > kc**2), fraction)

    return candidate


def analyze_mode_candidates(geometry, parameters, labels):
    """
    Compute actual beta and lossless-reference classification without JIT fields.

    Exact actual cutoff remains visible as beta=0 for the dialog diagnostic.
    No retained-mode or excitation setting is changed by this calculation.
    """
    cutoff = _cutoff_function(geometry, parameters)
    candidate = _candidate_factory(parameters)
    candidates = []
    for label in labels:
        mode = parse_mode_label(label)
        candidates.append(candidate(label, cutoff(mode.family, mode.m, mode.n)))
    return candidates


def _mode_orders(kind, family, m, phase):
    """
    Yield second indices in increasing cutoff order at fixed first index.
    """
    from itertools import count

    if kind != 'plate':
        start = 1 if kind != 'rect' or family == 'TM' or m == 0 else 0
        yield from count(start)
        return

    center = -phase/(2*pi)
    nearest = round(center)
    direction = 1 if center >= nearest else -1
    if m > 0 or phase+2*pi*nearest != 0:
        yield nearest
    for step in count(1):
        yield nearest+direction*step
        yield nearest-direction*step


def _ordered_cutoffs(geometry, parameters):
    """
    Merge cutoff sequences, opening new first indices at their lower bounds.
    """
    from heapq import heappop, heappush

    kind, a, b = geometry.kind, geometry.a, geometry.b
    phase = parameters.floquet_phase
    cutoff = _cutoff_function(geometry, parameters)
    cylindrical = kind in ('circular', 'coax')
    if kind == 'coax' or (kind == 'plate' and phase == 0):
        yield 0., ('TEM',)

    # For cylindrical modes the angular term in the transverse Rayleigh
    # quotient bounds kc by |m| divided by the outer radius. For the other
    # apertures the first transverse wave number alone supplies the bound.
    if cylindrical:
        inverse_length = 1/(a if kind == 'circular' else b)
    else:
        inverse_length = pi/(a if kind == 'rect' else b)
    heap = []
    next_m = 0
    while True:
        while not heap or next_m*inverse_length <= heap[0][0]:
            for family in ('TE', 'TM'):
                if next_m == 0 and family == 'TM' and not cylindrical:
                    continue
                orders = _mode_orders(kind, family, next_m, phase)
                n = next(orders)
                heappush(heap, (cutoff(family, next_m, n), family, next_m, n, orders))
            next_m += 1

        kc, family, m, n, orders = heappop(heap)
        labels = (f'{family}({m},{n})',)
        if cylindrical and m > 0:
            labels += (f'{family}({-m},{n})',)
        yield kc, labels
        n = next(orders)
        heappush(heap, (cutoff(family, m, n), family, m, n, orders))


def enumerate_mode_candidates(geometry, parameters, candidate_count=None):
    """
    Return all propagating modes and the longest-decaying additional modes.

    The default target is the propagating count plus three. Explicit targets
    below the propagating count are raised to that count. Complete cutoff
    groups and exact-cutoff diagnostics can increase the actual count.
    """
    candidate = _candidate_factory(parameters)
    candidates = []
    target = candidate_count
    previous_kc = None
    for kc, labels in _ordered_cutoffs(geometry, parameters):
        rows = [candidate(label, kc) for label in labels]
        if not rows[0].propagating:
            if target is None:
                target = len(candidates)+3
            if (not rows[0].at_cutoff and len(candidates) >= target
                    and (previous_kc is None or not isclose(kc, previous_kc, rel_tol=1e-12))):
                break
        # For fixed material and frequency, Im(beta) is nondecreasing in kc.
        candidates.extend(rows)
        previous_kc = kc
    return candidates


def analyze_portmodes(port, mesh, labels=None, *, choice=None):
    """
    Analyze the current aperture/material/frequency and record successful omega.

    Return geometry, parameters, and candidate records for the supplied labels
    (or the current configured basis). Each call reads current settings; omega
    alone is not used as a cache key. An explicit choice analyzes the dialog
    branch without changing the stored port mode. ParMesh calls are collective.
    """
    import numpy as np
    from .common import analyze_portgeometry, PortParameters
    from .geom_parallel_plate import analyze_portsetup

    if choice is None:
        choice = port._panel_mode_choice()
    phase = 0.
    if choice.startswith('Parallel-plate'):
        geometry, pair = analyze_portsetup(port, mesh)
        phase = np.deg2rad(float(pair.eval_phys_expr(pair.dphase_txt, 'dphase')[0]))
    else:
        geometry = analyze_portgeometry(port, mesh, choice=choice)
    freq, omega = port.get_root_phys().get_freq_omega()
    expressions = port.vt.get_panel_value(port, keys=['epsilonr', 'mur', 'sigma'])
    epsilonr, mur, sigma = [complex(port.eval_phys_expr(str(value), name)[0])
                     for value, name in zip(expressions, ('epsilonr', 'mur', 'sigma'))]
    if not (np.isfinite(omega) and omega > 0 and np.isfinite(epsilonr) and
            np.isfinite(mur) and np.isfinite(sigma) and np.isfinite(phase)):
        raise ValueError('Port analysis requires a positive frequency and finite material/Floquet values.')
    parameters = PortParameters(omega=omega, epsilonr=epsilonr, mur=mur, sigma=sigma, floquet_phase=phase)
    if labels is None:
        if choice in port.multimode_defaults:
            labels = port._mode_settings_for(choice)['retained'].split()
        else:
            family, indices = port.fundamental_modes[choice]
            labels = ['TEM' if family in ('TEM', 'Coax(TEM)') else
                      f'{family}({indices[0]},{indices[1]})']
    candidates = analyze_mode_candidates(geometry, parameters, labels)
    port._omega_before = omega
    return geometry, parameters, candidates
