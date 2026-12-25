"""Translate older EM3D saved settings."""
from petram.debug import init_dprints


dprint1 = init_dprints("EM3D_Port")[0]


def migrate_port_0(port):
    """
    Move verified version-0 selections to the analytical port choices.
    """
    if port.modemn is not None:
        return None

    if port.mode in ('TEM', 'Coax(TEM)'):
        choice = 'Parallel-plate(TEM)' if port.mode == 'TEM' else 'Coax(TEM)'
        return {'modemn': choice, 'mode_settings': port.mode_settings}

    if port.mode not in ('TE', 'Circular(TE)'):
        return None

    m, n = port.mn
    if port.mode == 'TE' and (m, n) == (1, 0):
        return {'modemn': 'Rect(TE10)', 'mode_settings': port.mode_settings}

    circular = port.mode == 'Circular(TE)'
    choice = 'Circular(MM)' if circular else 'Rect(MM)'
    label = f'TE({m},{n})'
    phase = str(port.inc_phase_txt)
    if circular and m < 0 and m % 2:
        # Legacy circular fields used J_m; analytical fields use J_abs(m).
        phase = f'({phase}) + 180'
    settings = {
        'retained': label,
        'excitation': {label: {'power': str(port.inc_amp_txt),
                               'phase': phase}},
        'candidate_count': None,
    }
    if circular:
        dprint1(f'{port.fullpath()}: legacy circular {label} loaded as {choice}. '
                'The saved drive now uses the analytical power normalization.')
    else:
        dprint1(f'{port.fullpath()}: legacy {label} loaded as {choice}. '
                'The selected mode, input power, and phase are preserved.')
    return {'modemn': choice, 'mode_settings': {**port.mode_settings, choice: settings}}
